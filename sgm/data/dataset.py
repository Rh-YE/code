import numpy as np
import os
import glob
from typing import Union, List, Dict, Optional
from .base import BaseDataset
from astropy.io import fits
def byte(data):
    """确保数据字节序正确"""
    if data.dtype.byteorder not in ('=', '|'):
        data = data.byteswap().view(data.dtype.newbyteorder())
    return data
class Dataset(BaseDataset):
    """
    统一数据集类，支持所有使用场景：
    1. 单一文件夹
    2. 多个文件夹（不匹配）
    3. 多个文件夹（匹配文件名交集）
    """
    
    def __init__(
        self,
        paths: Union[str, List[str], Dict[str, str]],
        image_folder='images',
        error_folder='RMS',
        label_folder='labels',
        match_files=False,
        use_labels=False,
        sample_ratio=None,
        **kwargs
    ):
        """
        初始化数据集
        
        Args:
            paths: 数据路径，支持：
                - 单个字符串：单一文件夹
                - 字符串列表：多个文件夹
                - 字典：带标识的多个文件夹，值可以是单个路径或路径列表
                  例如: {'euclid': path1, 'desi': path2}
                  或: {'euclid': [path1, path2], 'desi': [path3, path4]}
            image_folder: 图像文件夹名称
            error_folder: 误差图文件夹名称（默认为RMS）
            label_folder: 标签文件夹名称
            match_files: 是否匹配文件名交集（仅多文件夹时有效）
            use_labels: 是否使用标签
            sample_ratio: 采样比例（None表示使用全部数据）
            **kwargs: 传递给BaseDataset的其他参数
        """
        super().__init__(**kwargs)
        
        self.image_folder = image_folder
        self.error_folder = error_folder
        self.label_folder = label_folder
        self.match_files = match_files
        self.use_labels = use_labels
        self.sample_ratio = sample_ratio
        
        self._setup_paths(paths)
        self._collect_files()
        self._apply_sampling()
    
    def _setup_paths(self, paths):
        """设置路径结构"""
        # 检查是否为字典类型（包括普通dict和OmegaConf的DictConfig）
        if isinstance(paths, dict) or (hasattr(paths, 'items') and not isinstance(paths, str)):
            self.is_dict_paths = True
            # 处理字典值：每个值可能是单个路径或路径列表
            self.path_dict = {}
            for k, v in paths.items():
                # 检查值是否为可迭代类型（但不是字符串）
                if hasattr(v, '__iter__') and not isinstance(v, str):
                    # 值是列表，转换每个元素为字符串
                    self.path_dict[k] = [str(p) for p in v]
                else:
                    # 值是单个路径字符串
                    self.path_dict[k] = [str(v)]
            
            self.path_keys = list(self.path_dict.keys())
            # path_list 现在是嵌套列表：[[euclid_paths], [desi_paths]]
            self.path_list = [self.path_dict[k] for k in self.path_keys]
        # 检查是否为可迭代类型（包括list, tuple, OmegaConf的ListConfig）
        elif hasattr(paths, '__iter__') and not isinstance(paths, str):
            self.is_dict_paths = False
            self.path_list = [[str(p)] for p in paths]
            self.path_keys = [f'data_{i}' for i in range(len(self.path_list))]
            self.path_dict = {k: p for k, p in zip(self.path_keys, self.path_list)}
        else:
            # 单个字符串路径
            self.is_dict_paths = False
            self.path_list = [[str(paths)]]
            self.path_keys = ['data_0']
            self.path_dict = {'data_0': [str(paths)]}
        
        # 计算总路径数（展平后）
        total_paths = sum(len(paths) for paths in self.path_list)
        self.is_multi_paths = total_paths > 1
    
    def _get_image_dir(self, base_path):
        """获取图像目录"""
        if "20240604" in base_path:
            return base_path
        return os.path.join(base_path, self.image_folder)
    
    def _collect_files(self):
        """收集文件列表"""
        if self.is_multi_paths and self.match_files:
            self._collect_matched_files()
        else:
            self._collect_simple_files()
    
    def _collect_matched_files(self):
        """收集匹配文件（多文件夹求交集）"""
        folder_files = {}
        
        for key, path_list in self.path_dict.items():
            # 合并该key下所有路径的文件
            all_basenames = set()
            for path in path_list:
                img_dir = self._get_image_dir(path)
                if not os.path.exists(img_dir):
                    print(f"警告: 路径 {img_dir} 不存在，跳过")
                    continue
                
                print(f"正在收集文件: {key} - {img_dir}...")
                basenames = set()
                with os.scandir(img_dir) as entries:
                    for entry in entries:
                        if entry.is_file() and entry.name.endswith('.fits'):
                            basenames.add(entry.name)
                all_basenames.update(basenames)
                print(f"  找到 {len(basenames)} 个文件")
            
            folder_files[key] = all_basenames
            print(f"  {key} 总计: {len(all_basenames)} 个文件")
        
        if not folder_files:
            self.file_list = []
            print("未找到任何文件")
            return
        
        print("正在计算文件名交集...")
        common_files = set.intersection(*folder_files.values())
        self.file_list = sorted(list(common_files))
        
        print(f"找到 {len(self.file_list)} 个匹配文件（来自 {len(folder_files)} 个数据源）")
    
    def _collect_simple_files(self):
        """收集简单文件列表"""
        self.file_list = []
        
        for idx, path_list in enumerate(self.path_list):
            for path in path_list:
                img_dir = self._get_image_dir(path)
                if not os.path.exists(img_dir):
                    print(f"警告: 路径 {img_dir} 不存在，跳过")
                    continue
                
                print(f"正在收集文件: {img_dir}...")
                files = glob.glob(os.path.join(img_dir, "*.fits"))
                # 移除getsize检查以加快速度，假设所有FITS文件都是有效的
                basenames = [os.path.basename(f) for f in files]
                
                if self.is_multi_paths:
                    self.file_list.extend([(idx, bn) for bn in basenames])
                else:
                    self.file_list = basenames
                
                print(f"  找到 {len(basenames)} 个文件")
        
        total_path_count = sum(len(paths) for paths in self.path_list)
        print(f"总共加载了 {len(self.file_list)} 个文件（来自 {total_path_count} 个文件夹）")
    
    def _apply_sampling(self):
        """应用采样"""
        total_size = len(self.file_list)
        
        if self.sample_ratio is None or self.sample_ratio >= 1.0:
            self.sampled_indices = list(range(total_size))
        else:
            sample_count = int(total_size * self.sample_ratio)
            self.sampled_indices = sorted(
                np.random.choice(total_size, sample_count, replace=False).tolist()
            )
        
        if len(self.sampled_indices) < total_size:
            print(f"采样了 {len(self.sampled_indices)}/{total_size} 个样本")
    
    def __len__(self):
        return len(self.sampled_indices)
    
    def __getitem__(self, idx):
        """
        获取数据项
        
        处理流程：
        1. 重置裁剪位置和旋转角度（确保每个样本独立）
        2. 读取图像并处理（旋转→裁剪→归一化→标准化）
        3. 读取误差图并处理（旋转→裁剪，使用与图像相同的角度和位置）
        """
        self.reset_crop_positions()
        self.reset_rotation_angle()
        
        real_idx = self.sampled_indices[idx]
        
        if self.is_multi_paths and self.match_files:
            return self._get_matched_item(real_idx)
        elif self.is_multi_paths:
            return self._get_multi_item(real_idx)
        else:
            return self._get_single_item(real_idx)
    
    def _get_single_item(self, idx):
        """
        单文件夹模式
        
        注意：先处理图像（会生成旋转角度和裁剪位置），
             然后处理误差图（使用相同的旋转角度和裁剪位置）
        """
        filename = self.file_list[idx]
        path_list = self.path_list[0]
        
        # 从第一个可用路径读取（通常只有一个路径）
        path = path_list[0]
        
        # 1. 处理图像：旋转→裁剪→归一化→标准化
        img_path = os.path.join(self._get_image_dir(path), filename)
        image = self.read_fits(img_path)
        image = self.process_image(image)
        try:
            gt = byte(fits.getdata(img_path, 1))
            if gt.ndim == 2:
                gt = gt[None, ...]  # 扩充为1HW
        except:
            gt = image
        data = {'images': image, 'filename': filename, 'gt': gt} 
        # 2. 处理误差图：使用与图像相同的旋转角度和裁剪位置
        error = self._read_error_data(path, filename, 'data_0')
        if error is not None:
            data['error'] = error
        
        # 3. 读取标签
        if self.use_labels:
            label_path = os.path.join(path, self.label_folder, filename)
            if os.path.exists(label_path):
                data['label'] = np.load(label_path)
        
        return data
    
    def _get_multi_item(self, idx):
        """
        多文件夹模式（不匹配）
        
        注意：先处理图像，再处理误差图（使用相同的数据增强）
        """
        folder_idx, filename = self.file_list[idx]
        path_list = self.path_list[folder_idx]
        key = self.path_keys[folder_idx]
        
        # 从该数据源的路径列表中找到包含该文件的路径
        path = None
        for p in path_list:
            img_path = os.path.join(self._get_image_dir(p), filename)
            if os.path.exists(img_path):
                path = p
                break
        
        if path is None:
            raise FileNotFoundError(f"文件 {filename} 在数据源 {key} 的所有路径中都不存在")
        
        # 1. 处理图像
        img_path = os.path.join(self._get_image_dir(path), filename)
        image = self.read_fits(img_path)
        image = self.process_image(image, data_key=key)
        
        data = {
            'images': image, 
            'filename': filename,
            'source': key
        }
        
        # 2. 处理误差图（使用与图像相同的数据增强）
        error = self._read_error_data(path, filename, key)
        if error is not None:
            data['error'] = error
        
        # 3. 读取标签
        if self.use_labels:
            label_path = os.path.join(path, self.label_folder, filename)
            if os.path.exists(label_path):
                data['label'] = np.load(label_path)
        
        return data
    
    def _get_matched_item(self, idx):
        """
        匹配模式（多数据源）
        
        注意：对每个数据源，先处理图像再处理误差图，
             每个数据源使用独立的裁剪位置，但共享旋转角度
        """
        filename = self.file_list[idx]
        data = {'filename': filename}
        
        for key, path_list in self.path_dict.items():
            # 从该数据源的路径列表中找到包含该文件的路径
            path = None
            for p in path_list:
                img_path = os.path.join(self._get_image_dir(p), filename)
                if os.path.exists(img_path):
                    path = p
                    break
            
            if path is None:
                # 文件在该数据源中不存在，跳过
                continue
            
            # 1. 处理图像（每个数据源独立裁剪位置，共享旋转角度）
            img_path = os.path.join(self._get_image_dir(path), filename)
            image = self.read_fits(img_path)
            image = self.process_image(image, data_key=key)
            data[f'{key}_img'] = image
            
            # 2. 处理误差图（使用与对应图像相同的数据增强）
            error = self._read_error_data(path, filename, key)
            if error is not None:
                data[f'{key}_error'] = error
        
        # 3. 读取标签
        if self.use_labels:
            first_path_list = self.path_list[0]
            # 尝试从第一个路径列表中找到标签
            for p in first_path_list:
                label_path = os.path.join(p, self.label_folder, filename)
                if os.path.exists(label_path):
                    data['label'] = np.load(label_path)
                    break
        
        return data
    
    def _read_error_data(self, base_path, filename, data_key):
        """读取误差图数据"""
        error_path = os.path.join(base_path, self.error_folder, filename)
        return self.read_error_map(error_path, data_key)
