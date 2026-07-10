/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6217
 * Dataset record id: teacher::codenet_af24f143dc81c02e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_af24f143dc81c02e_simple_seed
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
int prime_mark_step(int *prinum, int n, int i) {
    int marked = 0;
    for (int j = i * 2; j < n; j += i) {
        int v = prinum[j];
        prinum[j] = v | 1;
        marked += (v == 0);
    }
    return marked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_mark_step(int *prinum, int n, int i)
{
    if (n <= 0 || i <= 0) return 0;

    const long long j0 = (long long)i * 2;
    if (j0 >= (long long)n) return 0;

    const long long total = (((long long)n - 1 - j0) / (long long)i) + 1;
    if (total <= 0) return 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t vcount_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    const ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

    long long k = 0;
    while (k + (long long)vlmax <= total) {
        int32_t *base = (int32_t *)(prinum + (int)(j0 + k * (long long)i));
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, stride, vlmax);

        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vcount = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vlmax), 1, m_zero, vlmax);
        vcount_acc = __riscv_vadd_vv_i32m1(vcount_acc, vcount, vlmax);

        vint32m1_t vnew = __riscv_vor_vx_i32m1(v, 1, vlmax);
        __riscv_vsse32_v_i32m1(base, stride, vnew, vlmax);

        k += (long long)vlmax;
    }

    long long rem = total - k;
    if (rem > 0) {
        int32_t *base = (int32_t *)(prinum + (int)(j0 + k * (long long)i));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_valid, (const int32_t *)base, stride, vlmax);

        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vlmax);
        vbool32_t m_zero_valid = __riscv_vmand_mm_b32(m_zero, m_valid, vlmax);
        vint32m1_t vcount = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vlmax), 1, m_zero_valid, vlmax);
        vcount_acc = __riscv_vadd_vv_i32m1(vcount_acc, vcount, vlmax);

        vint32m1_t vnew = __riscv_vor_vx_i32m1(v, 1, vlmax);
        __riscv_vsse32_v_i32m1_m(m_valid, base, stride, vnew, vlmax);
    }

    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount_acc, acc0, vlmax);

    int32_t sum = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&sum, red, vl1);
    return (int)sum;
}
