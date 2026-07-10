/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6033
 * Dataset record id: teacher::codenet_369db0276caec7f5_simple_seed::whitelist_strict_v1
 * sample_id: codenet_369db0276caec7f5_simple_seed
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
void mark_composite_flags(unsigned char *p, int n) {
    for (int i = 0; i <= n; ++i) {
        p[i] = 0;
    }
    for (int i = 2; i <= n; ++i) {
        unsigned char active = (unsigned char)(p[i] == 0);
        for (int j = i + i; j <= n; j += i) {
            p[j] = (unsigned char)(p[j] | active);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composite_flags(unsigned char *p, int n)
{
    if (n < 0) {
        return;
    }

    int len = n + 1;
    int idx = 0;
    while (idx < len) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(len - idx));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(p + idx, vz, vl);
        idx += (int)vl;
    }

    if (n < 4) {
        return;
    }

    {
        int start = 4;
        int count = (n - start) / 2 + 1;
        unsigned char *base = p + start;
        long stride = 2;
        int done = 0;
        while (done < count) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(count - done));
            vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
            __riscv_vsse8_v_u8m8(base + (long)done * stride, stride, vone, vl);
            done += (int)vl;
        }
    }

    for (int i = 3; i <= n; i += 2) {
        if (p[i] != 0) {
            continue;
        }

        int start = i + i;
        if (start > n) {
            continue;
        }

        int count = (n - start) / i + 1;
        unsigned char *base = p + start;
        long stride = i;
        int done = 0;
        while (done < count) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(count - done));
            vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
            __riscv_vsse8_v_u8m8(base + (long)done * stride, stride, vone, vl);
            done += (int)vl;
        }
    }
}
