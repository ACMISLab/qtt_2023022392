/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3281
 * Dataset record id: teacher::codenet_7c4f3eb79ce44143_simple_seed::grounded_direct_v1
 * sample_id: codenet_7c4f3eb79ce44143_simple_seed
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
int isPrime(const int *arr, int idx) {
    int num = arr[idx];
    if (num < 2) return 0;
    if (num == 2) return 1;
    for (int i = 2; i <= num / i; ++i) {
        if (num % i == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(const int *arr, int idx)
{
    int num = arr[idx];
    if (num < 2) return 0;
    if (num == 2) return 1;
    if ((num & 1) == 0) return 0;

    uint32_t unum = (uint32_t)num;
    int i = 3;
    while (i <= num / i) {
        int limit = num / i;
        size_t max_elems = (size_t)(((limit - i) >> 1) + 1);
        size_t vl = __riscv_vsetvl_e32m1(max_elems);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vstep = __riscv_vsll_vx_u32m1(vid, 1, vl);
        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vstep, (uint32_t)i, vl);

        vuint32m1_t vnum = __riscv_vmv_v_x_u32m1(unum, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(vnum, vdiv, vl);
        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) return 0;

        i += (int)(vl * 2);
    }
    return 1;
}
