/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5937
 * Dataset record id: teacher::codenet_fe0df8deab64022a_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe0df8deab64022a_simple_seed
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
void accumulate_lhs(const char *lhs, int n, const int mcxi[256], int *sum) {
    int bef = 1;
    for (int i = 0; i < n; ++i) {
        unsigned char ch = (unsigned char)lhs[i];
        if (ch >= '0' && ch <= '9') {
            bef = (int)(ch - '0');
        } else {
            sum[mcxi[ch]] += bef;
            bef = 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_lhs(const char *lhs, int n, const int mcxi[256], int *sum)
{
    int local[256];
    for (int i = 0; i < 256;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(256 - i));
        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4((int32_t *)(local + i), vz, vl);
        i += (int)vl;
    }

    if (n <= 0) return;

    int bef = 1;
    for (int i = 0; i < n; ++i) {
        unsigned char ch = (unsigned char)lhs[i];
        if (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') {
            bef = (int)(ch - (unsigned char)'0');
        } else {
            int idx = mcxi[ch];
            if ((unsigned)idx < 256u) {
                local[idx] += bef;
            } else {
                sum[idx] += bef;
            }
            bef = 1;
        }
    }

    for (int i = 0; i < 256;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(256 - i));
        vint32m4_t vs = __riscv_vle32_v_i32m4((const int32_t *)(sum + i), vl);
        vint32m4_t vlc = __riscv_vle32_v_i32m4((const int32_t *)(local + i), vl);
        vint32m4_t vo = __riscv_vadd_vv_i32m4(vs, vlc, vl);
        __riscv_vse32_v_i32m4((int32_t *)(sum + i), vo, vl);
        i += (int)vl;
    }
}
