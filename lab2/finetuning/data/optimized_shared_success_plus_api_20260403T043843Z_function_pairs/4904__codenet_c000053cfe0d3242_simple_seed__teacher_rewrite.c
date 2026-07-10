/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4904
 * Dataset record id: teacher::codenet_c000053cfe0d3242_simple_seed::grounded_direct_v1
 * sample_id: codenet_c000053cfe0d3242_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int check(const int *arr, int *out, int n){
    int count = 0;
    for(int i = 0; i < n; ++i){
        int match = (arr[i] == i * i);
        out[i] = match ? i : -1;
        count += match;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(const int *arr, int *out, int n)
{
    if (n <= 0) {
        return 0;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    const int vl_i = (int)vl;
    const int vec_end = n - (int)((size_t)n % vl);

    vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0, vl);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    const vuint32m1_t vneg1 = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);

    int i = 0;
    for (; i < vec_end; i += vl_i) {
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t sq = __riscv_vmul_vv_u32m1(idx, idx, vl);

        vuint32m1_t va = __riscv_vle32_v_u32m1((const uint32_t *)(arr + i), vl);
        vbool32_t match = __riscv_vmseq_vv_u32m1_b32(va, sq, vl);

        __riscv_vse32_v_u32m1((uint32_t *)(out + i), vneg1, vl);
        __riscv_vse32_v_u32m1_m(match, (uint32_t *)(out + i), idx, vl);

        acc = __riscv_vadd_vx_u32m1_m(match, acc, 1u, vl);
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(acc, vzero, vl);
    uint32_t count = __riscv_vmv_x_s_u32m1_u32(red);

    for (; i < n; i++) {
        int match = (arr[i] == i * i);
        out[i] = match ? i : -1;
        count += (uint32_t)match;
    }

    return (int)count;
}
