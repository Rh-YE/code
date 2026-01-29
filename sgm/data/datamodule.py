import torch
import numpy as np
from typing import Optional
from omegaconf import DictConfig
from pytorch_lightning import LightningDataModule
from sgm.util import get_obj_from_str
from .dataset import Dataset


class DataModule(LightningDataModule):
    """PyTorch Lightning数据模块"""
    
    def __init__(
        self,
        train: Optional[DictConfig] = None,
        validation: Optional[DictConfig] = None,
        test: Optional[DictConfig] = None,
    ):
        super().__init__()
        self.train_config = train
        self.val_config = validation
        self.test_config = test
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    def setup(self, stage: str = None):
        """设置数据集"""
        if self.train_config is not None:
            self.train_dataset = self._create_dataset(self.train_config.dataset)
        
        if self.val_config is not None:
            self.val_dataset = self._create_dataset(self.val_config.dataset)
        
        if self.test_config is not None:
            self.test_dataset = self._create_dataset(self.test_config.dataset)
    
    def _create_dataset(self, config: DictConfig) -> Dataset:
        """创建数据集实例"""
        config_params = config.params if 'params' in config else config
        
        # 处理路径参数，确保正确解析列表
        # 支持 'paths' (新) 和 'path' (旧) 两种参数名，优先使用 'paths'
        if 'paths' in config_params:
            paths = config_params.paths
        elif 'path' in config_params:
            paths = config_params.path
        else:
            raise ValueError("配置中必须包含 'paths' 或 'path' 参数")
        
        if hasattr(paths, 'to_container'):
            # OmegaConf对象，转换为Python原生类型
            paths = paths.to_container()
        
        dataset_args = {
            'paths': paths,
            'image_folder': config_params.get('image_folder', 'images'),
            'error_folder': config_params.get('error_folder', 'RMS'),
            'label_folder': config_params.get('label_folder', 'labels'),
            'match_files': config_params.get('match_files', False),
            'use_labels': config_params.get('use_labels', False),
            'sample_ratio': config_params.get('sample_ratio', None),
            'crop': config_params.get('crop', False),
            'normalize': config_params.get('normalize', False),
            'standardize': config_params.get('standardize', False),
            'mean': config_params.get('mean', None),
            'std': config_params.get('std', None),
            'target_h': config_params.get('target_h', 256),
            'target_w': config_params.get('target_w', 256),
            'random_crop': config_params.get('random_crop', False),
            'rotation_angle': config_params.get('rotation_angle', 0),
            'random_rotation': config_params.get('random_rotation', False),
            'pixel_scale': config_params.get('pixel_scale', 0.262),
            'error_type': config_params.get('error_type', 'rms'),
            'del_channel': config_params.get('del_channel', None),
            'reproj_wcs': config_params.get('reproj_wcs', False),
            'apply_zp_conv': config_params.get('apply_zp_conv', False),
            'from_zp': config_params.get('from_zp', 30),
            'to_zp': config_params.get('to_zp', 22.5),
        }
        
        if 'custom_fits_reader' in config_params:
            reader = config_params.custom_fits_reader
            if isinstance(reader, str):
                dataset_args['custom_fits_reader'] = get_obj_from_str(reader)
            else:
                dataset_args['custom_fits_reader'] = reader
        
        return Dataset(**dataset_args)
    
    def _get_dataloader(self, dataset, loader_config):
        """创建DataLoader"""
        loader_args = dict(loader_config)
        
        if dataset.is_multi_paths and dataset.match_files:
            loader_args['collate_fn'] = multimodal_collate_fn
        
        return torch.utils.data.DataLoader(dataset, **loader_args)
    
    def train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("训练数据集未配置")
        return self._get_dataloader(self.train_dataset, self.train_config.loader)
    
    def val_dataloader(self):
        if self.val_dataset is None:
            raise ValueError("验证数据集未配置")
        return self._get_dataloader(self.val_dataset, self.val_config.loader)
    
    def test_dataloader(self):
        if self.test_dataset is None:
            raise ValueError("测试数据集未配置")
        return self._get_dataloader(self.test_dataset, self.test_config.loader)


def multimodal_collate_fn(batch):
    """多模态数据collate函数（用于多数据源匹配场景）"""
    if not batch:
        return {}
    
    collated = {}
    sample_keys = batch[0].keys()
    
    for key in sample_keys:
        values = [sample[key] for sample in batch]
        
        if key == 'filename':
            collated[key] = values
        elif isinstance(values[0], np.ndarray):
            try:
                collated[key] = torch.from_numpy(np.stack(values))
            except Exception as e:
                print(f"堆叠 {key} 时出错: {e}")
                collated[key] = values
        elif isinstance(values[0], (int, float)):
            collated[key] = torch.tensor(values)
        else:
            collated[key] = values
    
    return collated

