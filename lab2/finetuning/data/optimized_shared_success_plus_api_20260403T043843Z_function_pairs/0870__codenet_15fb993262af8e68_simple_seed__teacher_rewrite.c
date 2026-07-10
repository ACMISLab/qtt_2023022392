/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0870
 * Dataset record id: teacher::codenet_15fb993262af8e68_simple_seed::grounded_direct_v1
 * sample_id: codenet_15fb993262af8e68_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void insert_unique_sorted_by_num(int *nums, unsigned int *sz, int a_num) {
    unsigned int i = 0;
    while (i < *sz && nums[i] < a_num) {
        i++;
    }
    if (i < *sz && nums[i] == a_num) {
        return;
    }
    unsigned int j = *sz;
    while (j > i) {
        nums[j] = nums[j - 1];
        j--;
    }
    nums[i] = a_num;
    (*sz)++;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void insert_unique_sorted_by_num(int *nums, unsigned int *sz, int a_num)
{
    unsigned int cur_sz = *sz;
    unsigned int i = 0;
    while (i < cur_sz && nums[i] < a_num) {
        i++;
    }
    if (i < cur_sz && nums[i] == a_num) {
        return;
    }

    size_t shift = (size_t)(cur_sz - i);
    while (shift > 0) {
        size_t vl = __riscv_vsetvl_e32m8(shift);
        size_t src = (size_t)i + shift - vl;
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(nums + src), vl);
        __riscv_vse32_v_i32m8((int32_t *)(nums + src + 1), v, vl);
        shift -= vl;
    }

    nums[i] = a_num;
    *sz = cur_sz + 1;
}
