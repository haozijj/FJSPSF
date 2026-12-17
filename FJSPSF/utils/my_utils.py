import json

def read_json(file_path):
    """
    读取JSON文件
    
    Args:
        file_path: JSON文件路径
        
    Returns:
        读取的JSON数据
    """
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return {"gantt_color": []}  # 如果文件不存在，返回默认值

def write_json(data, file_path):
    """
    写入JSON文件
    
    Args:
        data: 要写入的数据
        file_path: JSON文件路径
    """
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)