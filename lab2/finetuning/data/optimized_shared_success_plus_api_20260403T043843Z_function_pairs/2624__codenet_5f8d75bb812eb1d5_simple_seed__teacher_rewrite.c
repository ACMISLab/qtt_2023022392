/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2624
 * Dataset record id: teacher::codenet_5f8d75bb812eb1d5_simple_seed::grounded_direct_v1
 * sample_id: codenet_5f8d75bb812eb1d5_simple_seed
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
void shift_kind(const int *kind, int *nkind, int s) {
    for (int n = 0; n < 21; n++) {
        nkind[n] = (n < s) ? 0 : kind[n - s];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shift_kind(const int *kind, int *nkind, int s)
{
    const int total = 21;
    const int32_t *src = (const int32_t *)kind;
    int32_t *dst = (int32_t *)nkind;

    if (s >= total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)total);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        int i = 0;
        for (; i + (int)vl <= total; i += (int)vl) {
            __riscv_vse32_v_i32m1(dst + i, vz, vl);
        }
        for (; i < total; ++i) {
            dst[i] = 0;
        }
        return;
    }

    if (s <= 0) {
        src += (int)(-s);
        size_t vl = __riscv_vsetvl_e32m1((size_t)total);
        int i = 0;
        for (; i + (int)vl <= total; i += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
            __riscv_vse32_v_i32m1(dst + i, v, vl);
        }
        for (; i < total; ++i) {
            dst[i] = src[i];
        }
        return;
    }

    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)total);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        int i = 0;
        for (; i + (int)vl <= s; i += (int)vl) {
            __riscv_vse32_v_i32m1(dst + i, vz, vl);
        }
        for (; i < s; ++i) {
            dst[i] = 0;
        }
    }

    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)total);
        int len = total - s;
        int i = 0;
        for (; i + (int)vl <= len; i += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
            __riscv_vse32_v_i32m1(dst + (s + i), v, vl);
        }
        for (; i < len; ++i) {
            dst[s + i] = src[i];
        }
    }
}
