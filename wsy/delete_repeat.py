def is_single_number_line(line):
    # 判断该行是否只包含一个数字（整数或浮点数）
    parts = line.strip().split()
    if len(parts) == 1:
        try:
            float(parts[0])
            return True
        except ValueError:
            return False
    return False

def remove_duplicate_lines_except_single_number(input_path, output_path):
    seen = set()
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            line_strip = line.strip()
            if is_single_number_line(line_strip):
                # 单数字行，不去重，直接写
                fout.write(line)
            else:
                # 多数字行，去重处理
                if line_strip not in seen:
                    fout.write(line)
                    seen.add(line_strip)

if __name__ == "__main__":
    input_file = "/root/lanyun-tmp/PB-DSR/wsy/prototype_classification_result.txt"  # 输入文件路径
    output_file = "/root/lanyun-tmp/PB-DSR/wsy/prototype_classification_result_no_repeat.txt"  # 输出文件路径
    remove_duplicate_lines_except_single_number(input_file, output_file)
    print("处理完成，结果保存到", output_file)