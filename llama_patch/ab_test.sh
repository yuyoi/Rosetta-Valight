#!/bin/sh
# Stock vs Valight on ONE card, same binary. Set:
#   B   = llama.cpp build/bin (patched)      M = model.gguf
#   K   = Rosetta-Valight/kernels (built)    T = wikitext-2 wiki.test.raw
#   DEV = Vulkan device index (default 0)
: "${B:?set B}" "${M:?set M}" "${K:?set K}" "${T:?set T}"
export GGML_VK_VISIBLE_DEVICES=${DEV:-0}
for mode in ${MODES:-stock valight}; do
    if [ $mode = valight ]; then export GGML_VK_VALIGHT=$K; else unset GGML_VK_VALIGHT; fi
    echo "########## $mode"
    echo "=== perplexity, 40 chunks x 512 (prompt path)"
    $B/llama-perplexity -m $M -ngl 99 -f $T -c 512 --chunks 40 2>&1 | grep -E "Final estimate|Valight|error|failed|abort"
    echo "=== perplexity, 4 chunks x 512, batch 1 (chat path)"
    $B/llama-perplexity -m $M -ngl 99 -f $T -c 512 --chunks 4 -b 1 -ub 1 2>&1 | grep -E "Final estimate|Valight|error|failed|abort"
    echo "=== llama-bench pp512 / tg128"
    $B/llama-bench -m $M -ngl 99 -p 512 -n 128 -r 3 2>&1 | grep -E "pp512|tg128|error|abort"
    echo "=== batched-bench: 128-token prompts, 128 new tokens, 1-16 chats at once"
    $B/llama-batched-bench -m $M -ngl 99 -c 8192 -b 2048 -ub 512 -npp 128 -ntg 128 -npl 1,2,4,8,16 2>&1 | grep -E "^\||error|abort"
done
echo AB_DONE
