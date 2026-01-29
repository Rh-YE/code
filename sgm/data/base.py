import numpy as np
import os
import json
from astropy.io import fits
from sgm.util import get_obj_from_str
from .utils import (
    ensure_native_byteorder,
    normalize_image,
    center_crop,
    standardize_image,
    del_target_channel,
    get_crop_position,
    rotate_image_with_wcs,
    invvar_to_sigma,
    rms_to_sigma,
    reproj
)


class BaseDataset:
    """数据集基类，封装核心图像处理逻辑"""
    
    def __init__(
        self,
        crop=False,
        normalize=False,
        standardize=False,
        mean=None,
        std=None,
        target_h=256,
        target_w=256,
        random_crop=False,
        rotation_angle=0,
        random_rotation=False,
        pixel_scale=0.262,
        error_type='rms',
        custom_fits_reader=None,
        del_channel=None,
        reproj_wcs=False,
        apply_zp_conv=False,
        from_zp=30,
        to_zp=22.5
    ):
        """
        初始化基类
        
        Args:
            crop: 是否裁剪
            normalize: 是否归一化
            standardize: 是否标准化
            mean: 标准化均值
            std: 标准化标准差
            target_h: 目标高度
            target_w: 目标宽度
            random_crop: 是否随机裁剪
            rotation_angle: 固定旋转角度（任意角度，单位：度）
            random_rotation: 是否随机旋转（True时在0-360度之间均匀采样）
            pixel_scale: 像素尺度（角秒/像素，用于WCS旋转）
            error_type: 误差图类型（'rms' 或 'invvar'），默认'rms'
            custom_fits_reader: 自定义FITS读取器
            del_channel: 要删除的通道列表
            reproj_wcs: 是否进行WCS重投影
            apply_zp_conv: 是否应用零点转换
            from_zp: 源零点
            to_zp: 目标零点
        """
        self.crop = crop
        self.normalize = normalize
        self.standardize = standardize
        self.mean = np.array(mean) if mean is not None else None
        self.std = np.array(std) if std is not None else None
        self.target_h = target_h
        self.target_w = target_w
        self.target_size = (target_h, target_w)  # 修复：应该是元组而不是单个整数
        self.random_crop = random_crop
        self.rotation_angle = rotation_angle
        self.random_rotation = random_rotation
        self.pixel_scale = pixel_scale
        self.error_type = error_type
        self.custom_fits_reader = custom_fits_reader
        self.del_channel = del_channel
        self.reproj_wcs = reproj_wcs
        self.apply_zp_conv = apply_zp_conv
        self.from_zp = from_zp
        self.to_zp = to_zp
        
        self._crop_positions = {}
        self._current_rotation_angle = None
    
    def _get_crop_position(self, image, key='default'):
        """获取裁剪位置（支持多数据源独立裁剪位置）"""
        if key not in self._crop_positions:
            self._crop_positions[key] = None
        
        pos = get_crop_position(
            image, 
            self.target_h, 
            self.target_w, 
            self.random_crop, 
            self._crop_positions[key]
        )
        self._crop_positions[key] = pos
        return pos
    
    def reset_crop_positions(self):
        """重置所有裁剪位置"""
        self._crop_positions.clear()
    
    def _get_rotation_angle(self):
        """获取旋转角度（支持随机旋转）"""
        if not self.random_rotation:
            return self.rotation_angle
        
        if self._current_rotation_angle is not None:
            return self._current_rotation_angle
        
        # 随机旋转：在0-360度之间均匀采样
        angle = np.random.uniform(0, 360)
        self._current_rotation_angle = angle
        return angle
    
    def reset_rotation_angle(self):
        """重置旋转角度（用于每个样本）"""
        self._current_rotation_angle = None
    
    def process_image(self, image, data_key='default', is_error_map=False):
        """
        图像处理管道：旋转 → 裁剪 → 归一化 → 标准化
        
        Args:
            image: 输入图像
            data_key: 数据源标识（用于多数据源场景）
            is_error_map: 是否为误差图（误差图不进行归一化和标准化）
        """
        image = ensure_native_byteorder(image)
        
        if image.ndim == 2:
            image = image.reshape(1, image.shape[0], image.shape[1])
        
        # 1. 旋转（在原始数据上进行）
        angle = self._get_rotation_angle()
        if angle != 0:
            image = rotate_image_with_wcs(image, angle, self.pixel_scale)
        
        # 2. 裁剪
        if self.crop:
            pos = self._get_crop_position(image, data_key)
            image = center_crop(image, pos, self.target_size)
        
        # 3. 归一化（仅对图像，不对误差图）
        if not is_error_map and self.normalize:
            image = normalize_image(image)
        
        # 4. 标准化（仅对图像，不对误差图）
        if not is_error_map and self.standardize and self.mean is not None and self.std is not None:
            image = standardize_image(image, self.mean, self.std)
        
        return image.astype(np.float32)
    
    def read_fits(self, file_path, is_invvar=False):
        """
        读取FITS文件
        
        Args:
            file_path: FITS文件路径
            is_invvar: 是否为invvar数据
        """
        if self.custom_fits_reader is not None:
            data = self.custom_fits_reader(file_path)
            data = ensure_native_byteorder(data)
            
            if self.reproj_wcs:
                header = fits.getheader(file_path)
                data = reproj(
                    data, header,
                    apply_zp_conv=self.apply_zp_conv,
                    from_zp=self.from_zp,
                    to_zp=self.to_zp,
                    is_invvar=is_invvar
                )
            
            if self.del_channel is not None:
                data = del_target_channel(data, self.del_channel)
            
            return data
        
        with fits.open(file_path, memmap=False) as hdul:
            data = hdul[0].data.copy()
        
        if self.reproj_wcs:
            header = fits.getheader(file_path)
            data = reproj(
                data, header,
                apply_zp_conv=self.apply_zp_conv,
                from_zp=self.from_zp,
                to_zp=self.to_zp,
                is_invvar=is_invvar
            )
        
        if self.del_channel is not None:
            data = del_target_channel(data, self.del_channel)
        
        return data
    
    def read_error_map(self, error_path, data_key='default'):
        """
        读取误差图并转换为sigma（经过与图像相同的数据增强）
        sigma被裁剪到[1e-10, 1]范围，超出范围的值将被排除在loss计算之外
        
        Args:
            error_path: 误差图文件路径
            data_key: 数据源标识
        
        Returns:
            误差图数据（sigma格式，裁剪到[1e-10, 1]范围）
        """
        if not os.path.exists(error_path):
            return None
        
        data = self.read_fits(error_path, is_invvar=(self.error_type == 'invvar'))
        data = ensure_native_byteorder(data)
        if data.dtype != np.float32:
            data = data.astype(np.float32)
        
        # 转换到sigma（在数据增强之前）
        if self.error_type == 'invvar':
            # invvar -> sigma，并裁剪到[1e-10, 1]
            data = invvar_to_sigma(data, clip_min=1e-10, clip_max=1.0)
        else:
            # rms -> sigma（就是裁剪），并裁剪到[1e-10, 1]
            data = rms_to_sigma(data, clip_min=1e-10, clip_max=1.0)
        
        # 应用与图像相同的数据增强（旋转+裁剪），但不归一化和标准化
        data = self.process_image(data, data_key, is_error_map=True)
        return data
    
    def read_json(self, json_path):
        """读取JSON文件"""
        with open(json_path, 'r') as f:
            return json.load(f)
