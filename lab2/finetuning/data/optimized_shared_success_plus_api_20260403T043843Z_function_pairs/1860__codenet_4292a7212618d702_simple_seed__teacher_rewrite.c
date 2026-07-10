/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1860
 * Dataset record id: teacher::codenet_4292a7212618d702_simple_seed::grounded_direct_v1
 * sample_id: codenet_4292a7212618d702_simple_seed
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
int codenet_simple_seed_v2(const int *restrict num, int L,
                           const int *restrict kisyutu, int kisyutu_len,
                           int *restrict seen) {
    int maxnum = 0;
    int minnum = 0;
    for (int i = 0; i < L; ++i) {
        maxnum = maxnum * 10 + num[L - 1 - i];
        minnum = minnum * 10 + num[i];
    }

    int sa = maxnum - minnum;
    int hit = 0;
    for (int i = 0; i < kisyutu_len; ++i) {
        hit |= (kisyutu[i] == sa);
    }

    if (seen) {
        *seen = hit;
    }
    return sa;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_v2(const int *restrict num, int L, const int *restrict kisyutu, int kisyutu_len, int *restrict seen)
{
    int maxnum = 0;
    int minnum = 0;
    for (int i = 0; i < L; ++i) {
        maxnum = maxnum * 10 + num[L - 1 - i];
        minnum = minnum * 10 + num[i];
    }

    int sa = maxnum - minnum;
    int hit = 0;

    if (kisyutu_len > 0) {
        size_t count = (size_t)kisyutu_len;
        size_t vlmax = __riscv_vsetvl_e32m1(count);
        size_t vec_end = (count / vlmax) * vlmax;

        vbool32_t mhit = __riscv_vmclr_m_b32(vlmax);
        for (size_t i = 0; i < vec_end; i += vlmax) {
            vint32m1_t vk = __riscv_vle32_v_i32m1((const int32_t *)(kisyutu + i), vlmax);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vk, sa, vlmax);
            mhit = __riscv_vmor_mm_b32(mhit, meq, vlmax);
        }

        hit = (__riscv_vfirst_m_b32(mhit, vlmax) >= 0);

        for (size_t i = vec_end; i < count; ++i) {
            hit |= (kisyutu[i] == sa);
        }
    }

    if (seen) {
        *seen = hit;
    }
    return sa;
}
