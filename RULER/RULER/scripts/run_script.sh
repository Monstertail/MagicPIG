export K=1 # for quest page size is 8; for grape 1/2, it is 1.
export CUDA_VISIBLE_DEVICES=5
export sink=4 # sink token
export local=16 # local token
export model=8 # 0: MagicPIG; 1: Quest; 2: TopK 3: Oracle Sampling; 5: full attention;6:grape1; 7:pos;8: Grape2
export expid=0

if [ $model -eq 1 ]; then
    K=8 # for quest page size is 8; for grape 1/2, it is 1.
fi

# Create logs directory if it doesn't exist
mkdir -p logs

# export L=16 # LSH hyper-parameter for MagicPIG and number of selected pages for Quest
# bash run.sh llama3-8b-chat-128k synthetic $K $L $sink $local $model $expid 2>&1 | tee logs/grape1_K${K}_L${L}_sink${sink}_local${local}_model${model}_expid${expid}.log
# export L=32 # LSH hyper-parameter for MagicPIG and number of selected pages for Quest
# bash run.sh llama3-8b-chat-128k synthetic $K $L $sink $local $model $expid 2>&1 | tee logs/grape1_K${K}_L${L}_sink${sink}_local${local}_model${model}_expid${expid}.log
export L=64 # LSH hyper-parameter for MagicPIG and number of selected pages for Quest
bash run.sh llama3-8b-chat-128k synthetic $K $L $sink $local $model $expid 2>&1 | tee logs/grape1_K${K}_L${L}_sink${sink}_local${local}_model${model}_expid${expid}.log



if [ $model -eq 6 ]; then
    echo "finished grape1"
elif [ $model -eq 7 ]; then
    echo "finished pos"
elif [ $model -eq 8 ]; then
    echo "finished grape2"
fi