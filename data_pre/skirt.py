import numpy as np
from astropy.io import fits
import os
import glob
import yaml
import logging
from tqdm import tqdm
from multiprocessing import Pool
from functools import partial
from astropy.convolution import convolve_fft
from astropy.modeling.models import Gaussian2D
from astropy.convolution import discretize_model
from astropy.wcs import WCS
from astropy.io.fits import Header
from reproject import reproject_interp
from astropy.nddata import Cutout2D
from typing import Tuple, Optional

def gen_psf(fwhm, pixel_scale=0.262, kernel_size=21):
    """Generates a 2D Gaussian PSF kernel."""
    sigma_pixel = (fwhm / pixel_scale) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gaussian = Gaussian2D(
        amplitude=1,
        x_mean=(kernel_size-1)/2, y_mean=(kernel_size-1)/2, 
        x_stddev=sigma_pixel, y_stddev=sigma_pixel
    )
    img = discretize_model(gaussian, (0, kernel_size, 1), (0, kernel_size, 1))
    img /= np.sum(img)
    return img

def rotate(image, angle, pixel_scale=1.0):
    """Rotates an image using WCS and bicubic interpolation."""
    is_2d = image.ndim == 2
    if is_2d:
        image = image[np.newaxis, ...]
    c, h, w = image.shape
    cd_scale = pixel_scale / 3600.0
    header = Header({
        'NAXIS': 2, 'NAXIS1': w, 'NAXIS2': h,
        'CRPIX1': w/2, 'CRPIX2': h/2,
        'CRVAL1': 0.0, 'CRVAL2': 0.0,
        'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN',
        'CD1_1': -cd_scale, 'CD1_2': 0.0,
        'CD2_1': 0.0, 'CD2_2': cd_scale
    })
    input_wcs = WCS(header)
    angle_rad = np.deg2rad(angle)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    output_wcs = input_wcs.deepcopy()
    output_wcs.wcs.cd = cd_scale * np.array([
        [-cos_a, sin_a],
        [sin_a, cos_a]
    ])
    rotated = [
        np.nan_to_num(
            reproject_interp((image[i], input_wcs), output_wcs, 
                           shape_out=(h, w), order='bicubic')[0],
            nan=0.0, copy=False
        )
        for i in range(c)
    ]
    
    result = np.array(rotated)
    return result[0] if is_2d else result

def downsample(image: np.ndarray, factor: int) -> np.ndarray:
    """Downsamples image by averaging pixels (block reduction)."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    is_2d = image.ndim == 2
    if is_2d:
        image = image[np.newaxis, ...]
    c, h, w = image.shape
    if h % factor != 0 or w % factor != 0:
        raise ValueError("Image dimensions must be divisible by factor")
    new_h, new_w = h // factor, w // factor
    downsampled = np.zeros((c, new_h, new_w), dtype=image.dtype)
    for i in range(c):
        reshaped = image[i].reshape(new_h, factor, new_w, factor)
        downsampled[i] = reshaped.mean(axis=(1,3))
    return downsampled[0] if is_2d else downsampled

def center_crop(image, position, target_size):
    """Crops the image around a center position using Cutout2D."""
    if image.ndim == 2:
        cutout = Cutout2D(image, position, target_size, mode='partial', fill_value=0)
        return cutout.data
    
    cutout_data = []
    for i in range(image.shape[0]):
        cutout = Cutout2D(image[i], position, target_size, mode='partial', fill_value=0)
        cutout_data.append(cutout.data)
    return np.array(cutout_data)

def sky_from_zp(mu_sky_mag_per_arcsec2: float, zp_mag: float, 
                pix_scale_arcsec: float, expt: float) -> float:
    """Calculates sky background counts per pixel from surface brightness."""
    pix_area = pix_scale_arcsec**2
    counts_per_sec_per_arcsec2 = 10**(-0.4 * (mu_sky_mag_per_arcsec2 - zp_mag))
    counts_per_pixel = counts_per_sec_per_arcsec2 * pix_area * expt
    return counts_per_pixel

def observe(skirt, seeing_mean, bg_value, exp_t, rn=None, seed=None, 
            n_frames=3, seeing_std=None, pixel_scale=0.262, variable_seeing=True):
    """
    Simulates the observation process including PSF convolution and noise.
    
    Returns:
    - signal_mean: Average noise-free signal (e-/s)
    - observed_bgsub: Average observed image with background subtracted (e-/s)
    - sigma_bgsub: Error map (e-/s)
    - seeing_values: List of FWHM values used for each frame
    """
    if seed is not None:
        np.random.seed(seed)
    
    observed_stack = [] 
    signal_stack = [] 
    seeing_values = []
    
    for i in range(n_frames):
        # 1. Handle PSF generation
        if variable_seeing:
            current_seeing = np.abs(np.random.normal(seeing_mean, seeing_std))
            seeing_values.append(current_seeing)
            current_psf = gen_psf(current_seeing, pixel_scale, kernel_size=21)
        else:
            current_psf = gen_psf(seeing_mean, pixel_scale, kernel_size=21)
            if i == 0:
                seeing_values.append(seeing_mean)
        
        # 2. Convolve with PSF
        psf_normalized = current_psf / np.sum(current_psf)
        gt_psfed = convolve_fft(skirt, psf_normalized, normalize_kernel=False)
        signal_stack.append(gt_psfed)
        
        # 3. Poisson sampling for signal
        signal_sample = np.random.poisson(np.maximum(gt_psfed, 0))
        
        # 4. Poisson sampling for background
        bg_sample = np.random.poisson(np.maximum(bg_value, 0), size=gt_psfed.shape)
        
        # 5. Read noise (Gaussian)
        rn_sample = np.random.normal(0, rn, gt_psfed.shape)
        
        # 6. Total observed = Signal + Background + Read Noise
        observed = signal_sample + bg_sample + rn_sample
        observed_stack.append(observed)
    
    observed_stack = np.array(observed_stack)
    signal_stack = np.array(signal_stack)
    
    # 7. Multi-frame averaging
    observed_mean = np.mean(observed_stack, axis=0)
    signal_mean = np.mean(signal_stack, axis=0) 
    
    # 8. Background subtraction (using ideal knowledge)
    bg_measured = bg_value 
    observed_bgsub = observed_mean - bg_measured
    
    # 9. Error propagation (Variance of the mean)
    rn_sq = rn**2 if rn is not None else 0.0
    variance_single = np.maximum(observed_mean, 0) + rn_sq
    variance_mean = variance_single / n_frames
    sigma_bgsub = np.sqrt(variance_mean)
    
    return signal_mean/exp_t, observed_bgsub/exp_t, sigma_bgsub/exp_t, seeing_values

def pad_for_target_downsampled_size(image, target_size, factor):
    """Ensures image dimensions are compatible with downsampling and target size."""
    required_size = target_size * factor
    if image.ndim == 2:
        h, w = image.shape
        new_h = max(h, required_size)
        new_w = max(w, required_size)
        new_h = ((new_h + factor - 1) // factor) * factor
        new_w = ((new_w + factor - 1) // factor) * factor
        
        if new_h == h and new_w == w:
            return image
        
        padded = np.zeros((new_h, new_w), dtype=image.dtype)
        start_h = (new_h - h) // 2
        start_w = (new_w - w) // 2
        padded[start_h:start_h+h, start_w:start_w+w] = image
        return padded
    else:
        c, h, w = image.shape
        new_h = max(h, required_size)
        new_w = max(w, required_size)
        new_h = ((new_h + factor - 1) // factor) * factor
        new_w = ((new_w + factor - 1) // factor) * factor
        
        if new_h == h and new_w == w:
            return image
        
        padded = np.zeros((c, new_h, new_w), dtype=image.dtype)
        start_h = (new_h - h) // 2
        start_w = (new_w - w) // 2
        padded[:, start_h:start_h+h, start_w:start_w+w] = image
        return padded

class DatasetGenerator:
    def __init__(self, 
                 src_pattern="/data1/public/csst_mock/dataset/raw/*.fits",
                 output_root="Anonymize/dataset/",
                 **kwargs):
        
        # Default Parameters
        defaults = {
            "mu_sky": 23, "read_noise": 3, "n_frames": 2, "rotate_num": 1,
            "exposure_time": 60, "zp": 22.5, "pixel_scale": 0.1, "crop_size": 64,
            "downsample_factor": 3, "seeing": 1.0, "seeing_std": 0.3
        }
        self.config_params = {**defaults, **kwargs}
        for key, value in self.config_params.items():
            setattr(self, key, value)

        dir_name = f"skirt_sky{self.mu_sky}_rn{self.read_noise}_n{self.n_frames}_ept{self.exposure_time}"
        self.root = os.path.join(output_root, dir_name)
        self.files = glob.glob(src_pattern)
        self.dataset_types = ["train", "test", "valid"]
        self.splits = [0.7, 0.2, 0.1]
        self.factor = 10**(0.4 * (self.zp - 22.5))
        
        self._prepare_dirs()
        self._init_logger()
        self._save_config_yaml()

    def _prepare_dirs(self):
        """Initializes directory structure."""
        for split in self.dataset_types:
            for sub in ["images", "psf", "rms"]:
                os.makedirs(os.path.join(self.root, split, sub), exist_ok=True)

    def _init_logger(self):
        """Sets up the logger to output to both console and file."""
        log_file = os.path.join(self.root, "generation.log")
        self.logger = logging.getLogger(self.root)
        self.logger.setLevel(logging.INFO)
        
        if not self.logger.handlers:
            file_handler = logging.FileHandler(log_file, mode='w')
            file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(file_formatter)
            
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(file_formatter)
            
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
        
        self.logger.info(f"Initialized Dataset Root: {self.root}")

    def _save_config_yaml(self):
        """Saves current generator parameters to a YAML file."""
        config_path = os.path.join(self.root, "generator_config.yaml")
        with open(config_path, 'w') as f:
            yaml.dump(self.config_params, f, default_flow_style=False)
        self.logger.info(f"Configuration saved to: {config_path}")

    def process_single_file(self, args):
        """Internal worker function for processing a single image file."""
        file_path, split_name, file_idx, seed_base = args
        try:
            # Load raw data (assuming target is in HDU index 3)
            raw_data = fits.getdata(file_path)[3]
            
            for i in range(self.rotate_num):
                angle = 0 if self.rotate_num < 2 else np.random.uniform(0, 360)
                
                # Pre-processing
                rotated_image = rotate(raw_data, angle, self.pixel_scale) if angle != 0 else raw_data
                padded_image = pad_for_target_downsampled_size(
                    rotated_image, self.crop_size, self.downsample_factor
                )
                flux_image = downsample(padded_image, self.downsample_factor) * self.exposure_time 
                
                # Central Cropping
                h, w = flux_image.shape
                center_pos = (w // 2, h // 2)
                cropped_image = center_crop(flux_image, center_pos, (self.crop_size, self.crop_size))
                
                # Observation Simulation
                bg_value = sky_from_zp(self.mu_sky, self.zp, self.pixel_scale, self.exposure_time)
                seed = seed_base + file_idx
                
                gt, observed_bgsub, sigma_bgsub, _ = observe(
                    skirt=cropped_image,
                    seeing_mean=self.seeing,
                    seeing_std=self.seeing_std,
                    bg_value=bg_value,
                    rn=self.read_noise,
                    n_frames=self.n_frames,
                    seed=seed,
                    exp_t = self.exposure_time
                )
                
                # Normalization
                gt = gt / self.factor
                observed_bgsub = observed_bgsub / self.factor
                sigma_bgsub = sigma_bgsub / self.factor
                
                # Save results
                basename = os.path.splitext(os.path.basename(file_path))[0]
                output_name = f"{basename}_{file_idx:05d}_r{angle:.2f}.fits"
                
                # Save Multi-Extension FITS (Primary: observed, Ext1: GT, Ext2: Input Flux)
                primary_hdu = fits.PrimaryHDU(observed_bgsub)
                self._update_header(primary_hdu.header, basename, angle, bg_value, seed)
                
                hdul = fits.HDUList([
                    primary_hdu, 
                    fits.ImageHDU(gt, name='GT'), 
                    fits.ImageHDU(cropped_image, name='INPUT')
                ])
                hdul.writeto(os.path.join(self.root, split_name, "images", output_name), overwrite=True)
                
                # Save RMS error map
                rms_hdu = fits.PrimaryHDU(sigma_bgsub)
                rms_hdu.writeto(os.path.join(self.root, split_name, "rms", output_name), overwrite=True)
                
            return True
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return False

    def _update_header(self, header, basename, angle, bg_value, seed):
        """Updates FITS header with simulation metadata."""
        header['FNAME'] = basename
        header['ANGLE'] = angle
        header['BVALUE'] = bg_value
        header['RNOISE'] = self.read_noise
        header['NFRAMES'] = self.n_frames
        header['SEED'] = seed
        header['PIXSCALE'] = self.pixel_scale
        header['EXPTIME'] = self.exposure_time
        header['ZP'] = self.zp
        header['MUSKY'] = self.mu_sky

    def generate(self, num_processes=32):
        """Executes the full dataset generation pipeline."""
        self.logger.info("Starting dataset generation...")
        np.random.seed(42)
        n_files = len(self.files)
        indices = np.random.permutation(n_files)

        split_map = {
            "train": indices[:int(n_files * self.splits[0])],
            "test": indices[int(n_files * self.splits[0]):int(n_files * (self.splits[0] + self.splits[1]))],
            "valid": indices[int(n_files * (self.splits[0] + self.splits[1])):]
        }

        for split_name in self.dataset_types:
            self.logger.info(f"Processing {split_name} set...")
            current_indices = split_map[split_name]
            split_files = [self.files[i] for i in current_indices]
            
            seed_base = 42 + len(current_indices) * self.dataset_types.index(split_name)
            args_list = [(f, split_name, idx, seed_base) for idx, f in enumerate(split_files)]
            
            with Pool(processes=num_processes) as pool:
                results = list(tqdm(pool.imap(self.process_single_file, args_list), 
                                   total=len(args_list), desc=split_name))
            
            self.logger.info(f"Finished {split_name}: {sum(results)}/{len(split_files)} successful")
        
        self.logger.info("All datasets generated successfully.")
        return self.root