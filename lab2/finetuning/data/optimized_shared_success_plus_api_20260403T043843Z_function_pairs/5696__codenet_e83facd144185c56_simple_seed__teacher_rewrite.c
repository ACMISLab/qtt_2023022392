/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5696
 * Dataset record id: teacher::codenet_e83facd144185c56_simple_seed::grounded_direct_v1
 * sample_id: codenet_e83facd144185c56_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int count(const int *ary, const int *rev, int r, int c) {
    int ret = 0;
    for (int j = 0; j < c; j++) {
        int count0 = 0;
        int count1 = 0;
        for (int i = 0; i < r; i++) {
            if ((ary[i * c + j] ^ rev[i]) == 0) {
                count0++;
            } else {
                count1++;
            }
        }
        ret += (count0 > count1) ? count0 : count1;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count(const int *ary, const int *rev, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    const int32_t *ary32 = (const int32_t *)(const void *)ary;
    const int32_t *rev32 = (const int32_t *)(const void *)rev;
    ptrdiff_t byte_stride = (ptrdiff_t)c * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    int ret = 0;
    for (int j = 0; j < c; ++j) {
        vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);

        for (int i = 0; i < r; i += (int)vlmax) {
            size_t remaining = (size_t)(r - i);
            vbool32_t m_active =
                __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            const int32_t *abase = ary32 + (size_t)i * (size_t)c + (size_t)j;
            vint32m1_t vary = __riscv_vlse32_v_i32m1_m(m_active, abase, byte_stride, vlmax);
            vint32m1_t vrev = __riscv_vle32_v_i32m1_m(m_active, rev32 + i, vlmax);

            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vary, vrev, vlmax);
            meq = __riscv_vmand_mm_b32(meq, m_active, vlmax);
            vacc = __riscv_vadd_vx_u32m1_m(meq, vacc, 1u, vlmax);
        }

        __riscv_vsetvl_e32m1(vlmax);
        vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0u, 1);
        vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vinit, vlmax);
        int count0 = (int)__riscv_vmv_x_s_u32m1_u32(vsum);
        int count1 = r - count0;
        ret += (count0 > count1) ? count0 : count1;
    }

    return ret;
}
