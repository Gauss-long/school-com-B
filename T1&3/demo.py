import os

for root, dirs, files in os.walk('.'):
    # 打印当前目录路径
    print(f"\n目录: {os.path.abspath(root)}")
    
    # 打印所有子文件夹
    for dir_name in dirs:
        print(f"[文件夹] {os.path.join(root, dir_name)}")
    
    # 打印所有文件
    for file_name in files:
        print(f"[文件] {os.path.join(root, file_name)}")