#!/bin/bash

# 定义数据集中的所有类型
mvtec_path="/raid/zhangss/dataset/ADetection/mvtecAD/"
#categories='carpet grid leather tile wood bottle cable capsule hazelnut metal_nut pill screw toothbrush transistor zipper'
categories_texture='tile' #carpet grid leather tile wood pill
categories_object='capsule metal_nut transistor' #bottle cable capsule hazelnut metal_nut screw toothbrush transistor
categories_other='zipper' #pill zipper

# 循环处理每个类型
for category in $categories_texture; do
    
    base_paths="/home/zhangss/Tim.Zhang/DefectGen/sinfusion-code/outputs/bisenetseg/texture/init_1_10/${category}"

    # 寻找cur_paths包含的所有子目录
    sub_dirs=$(ls "${base_paths}")

    # 循环处理每个子目录
    for sub_dir in ${sub_dirs}; do

        # print sub_dir
        echo "${base_paths}/${sub_dir}"
        
        # 真实样本的路径
        src_paths="${mvtec_path}/${category}/test/${sub_dir}/000.png"

        # 设置其他路径
        root_paths="${base_paths}/${sub_dir}/" 
        real_paths="${base_paths}/${sub_dir}/sample_true/" 
        fake_paths="${base_paths}/${sub_dir}/sample_eval/"
        fake_paths_mask="${base_paths}/${sub_dir}/sample_eval/mask/"
        fake_paths_image="${base_paths}/${sub_dir}/sample_eval/image/"

        # 如果real_paths不存在，先创建
        if [ ! -d "${real_paths}" ]; then
            mkdir -p "${real_paths}"
        fi

        # 将真实样本复制到real_paths
        cp "${src_paths}" "${real_paths}"  

        # 创建fake_paths，将root_paths下的png文件移动到fake_paths
        if [ ! -d "${fake_paths}" ]; then 
            mkdir -p "${fake_paths}"
        fi
        mv "${root_paths}"/*.png "${fake_paths}"   

        if [ ! -d "${fake_paths_image}" ]; then
            mkdir -p "${fake_paths_image}"
        fi
        mv "${fake_paths}"/*.png "${fake_paths_image}"   

        if [ ! -d "${fake_paths_mask}" ]; then
            mkdir -p "${fake_paths_mask}"
        fi
        mv "${fake_paths_image}"/*_mask_.png "${fake_paths_mask}"   
        
        # 调用处理脚本进行评估
        python third_party/Metric/oneshot_evaluate.py --root_path "${root_paths}" --real_path "${real_paths}" --fake_path "${fake_paths_image}" --gpu_id 1

    done

    echo "----------------------------------------------"

done