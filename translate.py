# coding:utf-8
"""
Time: 2025/4/23 下午1:54
Author: eightyninth
File: translate.py
"""
unicode_str = r'郊'  # 原始 Unicode 编码（注意前面的 r 表示原始字符串）
decoded_char = unicode_str.encode('utf-8').decode('unicode-escape')
print(decoded_char)  # 输出：遇