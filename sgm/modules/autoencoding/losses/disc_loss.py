from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torchvision
from einops import rearrange
from matplotlib import colormaps
from matplotlib import pyplot as plt
from torchmetrics.functional import structural_similarity_index_measure as ssim
from ....util import default, instantiate_from_config
from ..lpips.loss.lpips import LPIPS
from ..lpips.model.model import weights_init
from ..lpips.vqperceptual import hinge_d_loss, vanilla_d_loss

import torch
import torch.fft as fft
import torch.nn.functional as F

from astropy.io import fits
import numpy as np
import os
import math
from tqdm import tqdm
import wandb

def write_grid(images, fn):
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()
    batch_size = images.shape[0]
    channels, height, width = images[0].shape
    grid_size = math.ceil(math.sqrt(batch_size))
    rows, cols = grid_size, grid_size
    
    grid_img = np.zeros((channels, rows * height, cols * width))
    
    for idx in range(batch_size):
        if idx >= rows * cols:
            break
        img = images[idx]
        row_idx = idx // cols
        col_idx = idx % cols
        
        grid_img[:, row_idx*height:(row_idx+1)*height, col_idx*width:(col_idx+1)*width] = img
    
    fits.writeto(fn, grid_img, overwrite=True)
    
def extract_step_data(i, images=None, invvars=None, rec=None, mask=None):
    os.makedirs("./step_data", exist_ok=True)
    if images is not None:
        write_grid(images, f"./step_data/step_{i}_grid.fits")
    if invvars is not None:
        write_grid(invvars, f"./step_data/step_{i}_invvar_grid.fits")
    if rec is not None:
        write_grid(rec, f"./step_data/step_{i}_rec_grid.fits")
    if mask is not None:
        write_grid(mask, f"./step_data/step_{i}_mask_grid.fits")
    
class DiscVAELoss(nn.Module):
    def __init__(
        self,
        logvar_init: float = 0.0,
        dims: int = 2,
        learn_logvar: bool = False,
        regularization_weights: Optional[Dict[str, float]] = None,
        additional_log_keys: Optional[List[str]] = None,
        loss_type: str = "chi2",
        use_mask: bool = False,  # 是否使用掩码
        mask_rules: Optional[Dict[str, Union[float, List[float]]]] = None,
        perceptual_weight: float = 0.0,
        use_random_perceptual: bool = False,
        cat_invvar: bool = False,
        normalize: bool = False,
        logvar: bool = False,
        cat_psf: bool = False,
        ssim_weight: float = 0.0,
        multiscale_chi2_weight: float = 0.0,
        multiscale_levels: int = 3,
        discriminator_config: Optional[Dict] = None,
        disc_start: int = 20001,
        disc_num_layers: int = 3,
        disc_in_channels: int = 4,
        disc_factor: float = 1.0,
        disc_weight: float = 0,
        disc_loss: str = "hinge",
    ):
        super().__init__()
        self.perceptual_loss = LPIPS(use_random_weights=use_random_perceptual, input_channels=disc_in_channels).eval() if perceptual_weight > 0 else None
        self.perceptual_weight = perceptual_weight
        self.dims = dims
        self.loss_type = loss_type
        self.use_mask = use_mask
        self.mask_rules = default(mask_rules, {})
        self.cat_invvar = cat_invvar
        self.normalize = normalize
        self.cat_psf = cat_psf
        self.ssim_weight = ssim_weight
        self.multiscale_chi2_weight = multiscale_chi2_weight
        self.multiscale_levels = multiscale_levels

        self.logvar = nn.Parameter(
            torch.full((), logvar_init), requires_grad=learn_logvar
        )
        self.learn_logvar = learn_logvar
        self.regularization_weights = default(regularization_weights, {})
        self.forward_keys = [
            "optimizer_idx",
            "global_step",
            "last_layer",
            "split",
            "regularization_log",
        ]

        self.additional_log_keys = set(default(additional_log_keys, []))
        self.additional_log_keys.update(set(self.regularization_weights.keys()))

        self.discriminator_weight = disc_weight
        if disc_weight > 0:
            discriminator_config = default(
                discriminator_config,
                {
                    "target": "sgm.modules.autoencoding.lpips.model.model.NLayerDiscriminator",
                    "params": {
                        "input_nc": disc_in_channels,
                        "n_layers": disc_num_layers,
                        "use_actnorm": False,
                    },
                },
            )
            self.discriminator = instantiate_from_config(discriminator_config).apply(weights_init)
            self.discriminator_iter_start = disc_start
            self.disc_loss = hinge_d_loss if disc_loss == "hinge" else vanilla_d_loss
            self.disc_factor = disc_factor
        else:
            self.discriminator = None
            self.discriminator_iter_start = disc_start
            self.disc_loss = None
            self.disc_factor = disc_factor

    def calculate_adaptive_weight(
        self, nll_loss: torch.Tensor, g_loss: torch.Tensor, last_layer: torch.Tensor
    ) -> torch.Tensor:
        nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
        g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def get_trainable_parameters(self) -> Iterator[nn.Parameter]:
        if self.discriminator is not None:
            return self.discriminator.parameters()
        else:
            return iter([])
    
    def get_trainable_autoencoder_parameters(self) -> Iterator[nn.Parameter]:
        if self.learn_logvar:
            yield self.logvar
        yield from ()
        
    def generate_mask(
        self, 
        inputs: torch.Tensor, 
        error: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        mask = torch.ones_like(inputs, dtype=torch.bool)
        
        if "images_min" in self.mask_rules:
            mask = mask & (inputs >= self.mask_rules["images_min"])
            
        if "images_max" in self.mask_rules:
            mask = mask & (inputs <= self.mask_rules["images_max"])
        
        if "images_equal" in self.mask_rules:
            mask = mask & (inputs == 0)
        
        # sigma误差图范围检查
        if error is not None:
            if error.shape != mask.shape:
                raise ValueError(f"error shape {error.shape} does not match mask shape {mask.shape}")
            if "error_min" in self.mask_rules:
                mask = mask & (error >= self.mask_rules["error_min"])
            else:
                mask = mask & (error >= 1e-5)
                
            if "error_max" in self.mask_rules:
                mask = mask & (error <= self.mask_rules["error_max"])
            else:
                mask = mask & (error <= 1.0)
        
        return mask
        
    def forward(
        self,
        inputs: torch.Tensor,
        reconstructions: torch.Tensor,
        error: Optional[torch.Tensor] = None,
        *,  # added because I changed the order here
        regularization_log: Dict[str, torch.Tensor],
        optimizer_idx: int,
        global_step: int,
        last_layer: torch.Tensor,
        split: str = "train",
        weights: Union[None, float, torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        log = dict()

        if self.dims > 2:
            inputs, reconstructions = map(
                lambda x: rearrange(x, "b c t h w -> (b t) c h w"),
                (inputs, reconstructions),
            )
        
        self.mask = self.generate_mask(inputs, error) if self.use_mask else torch.ones_like(inputs, dtype=torch.bool)
        
        if self.cat_psf:
            index = inputs.shape[1]//2
            psf = inputs[:, index:, :, :].contiguous()
            output = reconstructions[:, :index, :, :].contiguous()
            
            rec_loss = inputs[:, :index, :, :].contiguous() - output
        else:
            rec_loss = inputs.contiguous() - reconstructions.contiguous()
        
        if error is not None:
            chi2_loss, weighted_chi2_loss, median_chi2_loss = self.astro_nll_loss(inputs,rec_loss, weights, error, normalize=self.normalize, median=True)
            
            epsilon = 1e-8
            
            if self.mask is not None:
                masked_rec_loss = rec_loss * self.mask + torch.logical_not(self.mask) * rec_loss.detach() * 0.0
                masked_error = torch.where(self.mask, error, torch.ones_like(error))
            else:
                masked_rec_loss = rec_loss
                masked_error = error
            
            pixel_chi2 = (torch.abs(masked_rec_loss) / (masked_error + epsilon))**2  # [B, C, H, W]
            
            valid_pixels = self.mask.sum(dim=(2,3)) if self.mask is not None else torch.ones_like(pixel_chi2[:,:,0,0]) * pixel_chi2.shape[2] * pixel_chi2.shape[3]  # [B, C]
            
            channel_chi2 = pixel_chi2.sum(dim=(2,3)) / valid_pixels.clamp(min=1.0)  # [B, C]
            channel_chi2_np = channel_chi2.detach().cpu().numpy()
            for c in range(channel_chi2_np.shape[1]):
                channel_data = channel_chi2_np[:, c]
                valid_mask = np.isfinite(channel_data)
                if valid_mask.any():
                    valid_data = channel_data[valid_mask]
                    log[f"{split}/chi2_stats/channel_{c}/mean"] = float(np.mean(valid_data))
                    log[f"{split}/chi2_stats/channel_{c}/median"] = float(np.median(valid_data))
                    log[f"{split}/chi2_stats/channel_{c}/std"] = float(np.std(valid_data))
            
        ssim_loss, weighted_ssim_loss = self.ssim_loss(inputs, reconstructions, weights)
        mse_loss, weighted_mse_loss = self.mse_loss(rec_loss**2, weights)
        mae_loss, weighted_mae_loss = self.mse_loss(torch.abs(rec_loss), weights)
        cross_entropy_loss, weighted_cross_entropy_loss = self.cross_entropy_loss(rec_loss, error, weights)
        flux_consistency_loss, weighted_flux_consistency_loss = self.flux_consistency_loss(inputs, reconstructions, weights)
        poison_nll_loss, weighted_poison_nll_loss = self.poison_nll(inputs, reconstructions, weights, error)
        if self.multiscale_chi2_weight > 0 and error is not None:
            multiscale_chi2_loss, weighted_multiscale_chi2_loss = self.multiscale_chi2_loss(inputs, reconstructions, error, weights)
        else:
            multiscale_chi2_loss, weighted_multiscale_chi2_loss = torch.tensor(0.0, device=inputs.device), torch.tensor(0.0, device=inputs.device)
        
        if self.perceptual_weight > 0:
            p_loss = self.perceptual_loss(
                inputs.contiguous(), reconstructions.contiguous()
            )
            if isinstance(p_loss, torch.Tensor) and p_loss.dim() > 0:
                p_loss = p_loss.mean()
        else:
            p_loss = torch.tensor(0.0, device=inputs.device)
        
        if optimizer_idx == 0:
            if self.loss_type == "chi2":
                loss = weighted_chi2_loss
            elif self.loss_type == "poison_nll":
                loss = weighted_poison_nll_loss
            elif self.loss_type == "mse":
                loss = weighted_mse_loss
            elif self.loss_type == "cross_entropy":
                loss = weighted_cross_entropy_loss
            elif self.loss_type == "flux_consistency":
                loss = weighted_flux_consistency_loss
            elif self.loss_type == "mae":
                loss = weighted_mae_loss
            elif self.loss_type == "chi2_log":
                loss = torch.abs(torch.log(weighted_chi2_loss-1))
            
            if self.discriminator is not None and self.discriminator_weight > 0 and (global_step >= self.discriminator_iter_start or not self.training):
                logits_fake = self.discriminator(reconstructions.contiguous())
                g_loss = -torch.mean(logits_fake)
                if self.training:
                    d_weight = self.calculate_adaptive_weight(
                        loss, g_loss, last_layer=last_layer
                    )
                else:
                    d_weight = torch.tensor(1.0)
            else:
                d_weight = torch.tensor(0.0)
                g_loss = torch.tensor(0.0, requires_grad=True)

            if self.perceptual_weight > 0:
                loss = loss + self.perceptual_weight * p_loss
            if self.ssim_weight > 0:
                loss = loss + self.ssim_weight * ssim_loss
            if self.multiscale_chi2_weight > 0:
                loss = loss + self.multiscale_chi2_weight * weighted_multiscale_chi2_loss

            loss = loss + d_weight * self.disc_factor * g_loss
            for k in regularization_log:
                if k in self.regularization_weights:
                    loss = loss + self.regularization_weights[k] * regularization_log[k]
                if k in self.additional_log_keys:
                    log[f"{split}/{k}"] = regularization_log[k].detach().float().mean()

            log.update(
                {
                    f"{split}/loss/median_chi2": median_chi2_loss.detach().mean(),
                    f"{split}/loss/total": loss.clone().detach().mean(),
                    f"{split}/loss/mse": mse_loss.detach().mean(),
                    f"{split}/loss/mae": mae_loss.detach().mean(),
                    f"{split}/loss/chi2": chi2_loss.detach().mean(),
                    f"{split}/loss/KL": cross_entropy_loss.detach().mean(),
                    f"{split}/loss/flux": flux_consistency_loss.detach().mean(),
                    f"{split}/loss/poison_nll": poison_nll_loss.detach().mean(),
                    f"{split}/step": global_step,
                }
            )
            if self.ssim_weight > 0:
                log.update(
                    {
                        f"{split}/loss/ssim": ssim_loss.detach().mean(),
                    }
                )
            if self.perceptual_weight > 0:
                log.update(
                    {
                        f"{split}/loss/p_loss": p_loss.detach().mean(),
                    }
                )
            if self.multiscale_chi2_weight > 0:
                log.update(
                    {
                        f"{split}/loss/multiscale_chi2": multiscale_chi2_loss.detach().mean(),
                    }
                )
            return loss, log
        elif optimizer_idx == 1 and self.discriminator is not None and self.discriminator_weight > 0:
            logits_real = self.discriminator(inputs.contiguous().detach())
            logits_fake = self.discriminator(reconstructions.contiguous().detach())

            if global_step >= self.discriminator_iter_start or not self.training:
                d_loss = self.disc_factor * self.disc_loss(logits_real, logits_fake)
            else:
                d_loss = torch.tensor(0.0, requires_grad=True)

            log = {
                f"{split}/loss/disc": d_loss.clone().detach().mean(),
                f"{split}/logits/real": logits_real.detach().mean(),
                f"{split}/logits/fake": logits_fake.detach().mean(),
            }
            return d_loss, log
        else:
            if optimizer_idx == 1:
                d_loss = torch.tensor(0.0, requires_grad=True)
                log = {
                    f"{split}/loss/disc": d_loss.clone().detach().mean(),
                    f"{split}/logits/real": torch.tensor(0.0),
                    f"{split}/logits/fake": torch.tensor(0.0),
                }
                return d_loss, log
            else:
                raise NotImplementedError(f"Unknown optimizer_idx {optimizer_idx}")

    def ssim_loss(
        self,
        inputs: torch.Tensor,
        reconstructions: torch.Tensor,
        weights: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ssim_value = ssim(inputs*self.mask, reconstructions*self.mask)
        if isinstance(ssim_value, tuple):
            ssim_value = ssim_value[0]
        ssim_loss = 1.0 - ssim_value
        return ssim_loss, ssim_loss
    
    def mask_loss(self, loss: torch.Tensor, normalize: bool = False, inputs: Optional[torch.Tensor] = None) -> torch.Tensor:
        if normalize:
            assert inputs is not None
        _, C, _, _ = loss.shape
        masked_loss = loss * self.mask + torch.logical_not(self.mask) * loss.detach() * 0.0
        valid_pixels = self.mask.sum(dim=(2,3))  # [B, C]
        valid_channels = (valid_pixels > 0)  # [B, C]
        
        valid_channels_count = valid_channels.sum(dim=1)  # [B]
        all_invalid_samples = (valid_channels_count == 0)
        valid_channels_count = valid_channels_count.clamp(min=1.0)  # [B]
        loss_sum = masked_loss.sum(dim=(2,3))  # [B, C]
        loss_mean = torch.where(
            valid_channels,
            loss_sum / valid_pixels.clamp(min=1.0),
            torch.zeros_like(loss_sum)
        )  # [B, C]
        
        if normalize:
            channel_max = torch.max(torch.max(torch.abs(inputs), dim=2)[0], dim=2)[0]  # [B, C]
            channel_max = channel_max.clamp(min=1e-8)
            loss_mean = loss_mean / channel_max
        sample_loss = loss_mean.sum(dim=1) / valid_channels_count  # [B]
        
        sample_loss = torch.where(
            all_invalid_samples,
            torch.zeros_like(sample_loss, requires_grad=False),
            sample_loss
        )
        
        return sample_loss

    def weighted_loss(
        self,
        loss: torch.Tensor,
        weights: Optional[Union[float, torch.Tensor]] = None,
        median: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        input loss shape: [B, C, H, W], [B, C], [B], only mean the input loss
        """
        weighted_loss = loss
        if weights is not None:
            weighted_loss = weights * loss
        weighted_loss = torch.mean(weighted_loss)
        if median:
            median_loss = torch.median(loss)
            return loss, weighted_loss, median_loss
        else:
            return loss, weighted_loss
    
    def flux_consistency_loss(
        self,
        inputs: torch.Tensor,
        reconstructions: torch.Tensor,
        weights: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        masked_inputs = inputs * self.mask + torch.logical_not(self.mask) * inputs.detach() * 0.0
        masked_reconstructions = reconstructions * self.mask + torch.logical_not(self.mask) * reconstructions.detach() * 0.0
        epsilon = 1e-5
        input_total_flux = torch.abs(masked_inputs).sum(dim=(2,3)) + epsilon
        rec_total_flux = torch.abs(masked_reconstructions).sum(dim=(2,3)) + epsilon
        
        input_total_flux = 22.5-2.5*torch.log10(input_total_flux)
        rec_total_flux = 22.5-2.5*torch.log10(rec_total_flux)
        
        loss = torch.abs(input_total_flux - rec_total_flux)
        
        return self.weighted_loss(loss, weights)
    
    def mse_loss(
        self,
        rec_loss: torch.Tensor,
        weights: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rec_loss = self.mask_loss(rec_loss)
        return self.weighted_loss(rec_loss, weights)
    
    def astro_nll_loss(
        self,
        inputs: torch.Tensor,
        rec_loss: torch.Tensor,
        weights: Optional[Union[float, torch.Tensor]] = None,
        error: Optional[torch.Tensor] = None,
        normalize: bool = False,
        logvar:bool=False,
        median:bool=False,
        target_chi2=1.0,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        epsilon = 1e-8
        if self.mask is not None:
            masked_rec_loss = rec_loss * self.mask + torch.logical_not(self.mask) * rec_loss.detach() * 0.0
            masked_error = torch.where(self.mask, error, torch.ones_like(error))
        else:
            masked_rec_loss = rec_loss
            masked_error = error
        nll_loss = (masked_rec_loss**2) / (2 * masked_error**2 + epsilon)
        nor_nll_loss = self.mask_loss(nll_loss, normalize=normalize, inputs=inputs)
        nll_loss = self.mask_loss(nll_loss)
        return self.weighted_loss(nor_nll_loss, weights, median=median)
    def poison_nll(
        self,
        inputs: torch.Tensor,
        gen: torch.Tensor,
        weights: Optional[Union[float, torch.Tensor]] = None,
        error: Optional[torch.Tensor] = None,
        normalize: bool = False,
        logvar: bool = False,
        median: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        epsilon = 1e-8
        # Ensure all operations are done in PyTorch, not numpy
        if self.mask is not None:
            masked_error = torch.where(self.mask, error, torch.ones_like(error))
            masked_inputs = torch.where(self.mask, inputs, torch.ones_like(inputs))
            masked_gen = torch.where(self.mask, gen, torch.ones_like(gen))
        else:
            masked_error = error
            masked_inputs = inputs
            masked_gen = gen
        nll_loss = masked_gen - masked_inputs * torch.log(masked_gen + epsilon)
        nor_nll_loss = self.mask_loss(nll_loss, normalize=normalize, inputs=inputs)
        nll_loss = self.mask_loss(nll_loss)
        return self.weighted_loss(nor_nll_loss, weights, median=median)

    def cross_entropy_loss(
        self,
        rec_loss: torch.Tensor,
        error: torch.Tensor,
        weights: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        masked_rec_loss = rec_loss * self.mask + torch.logical_not(self.mask) * rec_loss.detach() * 0.0
        masked_error = error * self.mask + torch.logical_not(self.mask) * error.detach() * 0.0
        epsilon = 1e-5
        # residual/sigma
        residual = torch.abs(masked_rec_loss) / (masked_error + epsilon)
        cross_entropy = 0.5 * residual**2 + 0.5 * torch.log(torch.tensor(2 * np.pi, device=residual.device))
        
        cross_entropy = self.mask_loss(cross_entropy)
        
        return self.weighted_loss(cross_entropy, weights)
    
    def multiscale_chi2_loss(
        self,
        inputs: torch.Tensor,
        reconstructions: torch.Tensor,
        error: torch.Tensor,
        weights: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        chi2_losses = []
        curr_inputs = inputs
        curr_reconstructions = reconstructions
        curr_error = error
        curr_mask = self.mask
        epsilon = 1e-8
        rec_loss = curr_inputs - curr_reconstructions
        if curr_mask is not None:
            masked_rec_loss = rec_loss * curr_mask + torch.logical_not(curr_mask) * rec_loss.detach() * 0.0
            masked_error = torch.where(curr_mask, curr_error, torch.ones_like(curr_error))
        else:
            masked_rec_loss = rec_loss
            masked_error = curr_error
        nll_loss = (torch.abs(masked_rec_loss) / (masked_error + epsilon))**2
        chi2_loss = self.mask_loss(nll_loss)
        chi2_losses.append(chi2_loss)
        min_size = min(curr_inputs.shape[2], curr_inputs.shape[3])
        max_levels = int(np.floor(np.log2(min_size)))
        levels = max_levels
        for level in range(1, levels):
            curr_inputs = F.avg_pool2d(curr_inputs, kernel_size=2, stride=2)
            curr_reconstructions = F.avg_pool2d(curr_reconstructions, kernel_size=2, stride=2)
            curr_error = F.avg_pool2d(curr_error, kernel_size=2, stride=2) / 2.0
            curr_rec_loss = curr_inputs - curr_reconstructions
            if curr_mask is not None:
                curr_mask_float = curr_mask.float()
                curr_mask_ratio = F.avg_pool2d(curr_mask_float, kernel_size=2, stride=2)
                safe_mask_ratio = torch.zeros_like(curr_error)
                min_batch = min(curr_mask_ratio.shape[0], curr_error.shape[0])
                min_channel = min(curr_mask_ratio.shape[1], curr_error.shape[1])
                min_height = min(curr_mask_ratio.shape[2], curr_error.shape[2])
                min_width = min(curr_mask_ratio.shape[3], curr_error.shape[3])
                safe_mask_ratio[:min_batch, :min_channel, :min_height, :min_width] = \
                    curr_mask_ratio[:min_batch, :min_channel, :min_height, :min_width]
                if curr_mask_ratio.shape[1] == 1 and curr_error.shape[1] > 1:
                    for c in range(1, curr_error.shape[1]):
                        safe_mask_ratio[:min_batch, c, :min_height, :min_width] = \
                            curr_mask_ratio[:min_batch, 0, :min_height, :min_width]
                
                curr_mask_ratio = safe_mask_ratio
                curr_binary_mask = curr_mask_ratio > 0.5
                masked_curr_error = torch.where(curr_binary_mask, curr_error, torch.ones_like(curr_error))
            else:
                masked_curr_error = curr_error
            curr_nll_loss = (torch.abs(curr_rec_loss) / (masked_curr_error + epsilon))**2
            if curr_mask is not None:
                temp_mask = (curr_mask_ratio > 0)
                curr_chi2_loss = self._multiscale_mask_loss(curr_nll_loss, temp_mask, curr_mask_ratio)
            else:
                curr_chi2_loss = torch.mean(curr_nll_loss, dim=(1, 2, 3))
                
            chi2_losses.append(curr_chi2_loss)
        chi2_losses = torch.stack(chi2_losses, dim=0)  # [levels, B]
        avg_chi2_loss = torch.mean(chi2_losses, dim=0)  # [B]
        return self.weighted_loss(avg_chi2_loss, weights)
    
    def _multiscale_mask_loss(self, loss: torch.Tensor, mask: torch.Tensor, mask_ratio: torch.Tensor) -> torch.Tensor:
        masked_loss = loss * mask
        valid_pixels = mask.sum(dim=(1, 2, 3)).clamp(min=1.0)  # [B]
        sample_loss = masked_loss.sum(dim=(1, 2, 3)) / valid_pixels  # [B]
        return sample_loss
