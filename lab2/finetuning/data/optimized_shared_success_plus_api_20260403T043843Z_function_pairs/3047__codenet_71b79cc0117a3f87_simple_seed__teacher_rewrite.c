/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3047
 * Dataset record id: teacher::codenet_71b79cc0117a3f87_simple_seed::grounded_direct_v1
 * sample_id: codenet_71b79cc0117a3f87_simple_seed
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
int simple_seed(int *restrict v, int l, int tmp) {
    for (int i = 0; i < l - 1; ++i) {
        for (int j = i + 1; j < l; ++j) {
            int a = v[i];
            int b = v[j];
            int swap_needed = (b > a);
            v[i] = swap_needed ? b : a;
            v[j] = swap_needed ? a : b;
        }
    }

    int tmp2 = 0;
    for (int i = 0; i < l; ++i) {
        tmp2 = tmp2 * 10 + v[i];
    }
    return tmp2 - tmp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict v, int l, int tmp)
{
    for (int i = 0; i < l - 1; ++i) {
        int a = v[i];
        for (int j = i + 1; j < l; ++j) {
            int b = v[j];
            if (b > a) {
                v[j] = a;
                a = b;
            }
        }
        v[i] = a;
    }

    if (l <= 0) {
        return -tmp;
    }

    int32_t weights[l];
    long long pow10 = 1;
    for (int i = l - 1; i >= 0; --i) {
        weights[i] = (int32_t)pow10;
        pow10 *= 10;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)l);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;

    for (ptrdiff_t idx = 0; idx < (ptrdiff_t)l; idx += (ptrdiff_t)vlmax) {
        size_t remaining = (size_t)((ptrdiff_t)l - idx);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t vdigits = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(v + idx), vlmax);
        vint32m1_t vweights = __riscv_vle32_v_i32m1_m(m, weights + idx, vlmax);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdigits, vweights, vlmax);

        vsum = __riscv_vadd_vv_i32m1_m(m, vsum, vprod, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t tmp2 = 0;
    __riscv_vse32_v_i32m1(&tmp2, vred, 1);

    return (int)tmp2 - tmp;
}
