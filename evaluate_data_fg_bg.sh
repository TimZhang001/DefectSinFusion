#!/bin/bash

# 定义数据集中的所有类型
mvtec_path="/raid/zhangss/dataset/ADetection/mvtecAD/"
#categories='carpet grid leather tile wood bottle cable capsule hazelnut metal_nut pill screw toothbrush transistor zipper'
categories_texture='carpet grid leather tile wood' #carpet grid leather tile wood
categories_object='bottle cable capsule hazelnut metal_nut screw toothbrush transistor' #bottle cable capsule hazelnut metal_nut screw toothbrush transistor
categories_other='pill' #pill zipper

# 循环处理每个类型
for category in $categories_other; do
    
    base_paths="/home/zhangss/Tim.Zhang/DefectGen/sinfusion-code/outputs/bisenetseg/other/init_15_30/${category}"

    # 寻找cur_paths包含的所有子目录
    sub_dirs=$(ls "${base_paths}")

    # 循环处理每个子目录
    for sub_dir in ${sub_dirs}; do

        # print sub_dir
        echo "${base_paths}/${sub_dir}"
        
        # 真实样本的路径
        src_image_paths="${mvtec_path}/${category}/test/${sub_dir}/000.png"
        src_mask_paths="${mvtec_path}/${category}/ground_truth/${sub_dir}/000_mask.png"

        # 设置其他路径
        root_paths="${base_paths}/${sub_dir}/" 
        real_paths="${base_paths}/${sub_dir}/sample_true/"
        real_paths_mask="${base_paths}/${sub_dir}/sample_true/mask/"
        real_paths_image="${base_paths}/${sub_dir}/sample_true/image/"

        fake_paths="${base_paths}/${sub_dir}/sample_eval/"
        fake_paths_mask="${base_paths}/${sub_dir}/sample_eval/mask/"
        fake_paths_image="${base_paths}/${sub_dir}/sample_eval/image/"

        # 如果real_paths不存在，先创建
        if [ ! -d "${real_paths}" ]; then
            mkdir -p "${real_paths}"
        fi

        if [ ! -d "${real_paths_mask}" ]; then
            mkdir -p "${real_paths_mask}"
        fi

        if [ ! -d "${real_paths_image}" ]; then
            mkdir -p "${real_paths_image}"
        fi

        # 将真实样本复制到real_paths
        cp "${src_image_paths}" "${real_paths_image}"
        cp "${src_mask_paths}" "${real_paths_mask}"    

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
        python third_party/Metric/oneshot_evaluate_fg_bg.py --root_path "${root_paths}" --real_path "${real_paths_image}" --fake_path "${fake_paths_image}" --gpu_id 1

    done

    echo "----------------------------------------------"

done