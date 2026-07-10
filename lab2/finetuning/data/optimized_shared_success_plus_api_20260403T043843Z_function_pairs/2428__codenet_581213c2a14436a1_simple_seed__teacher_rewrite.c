/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2428
 * Dataset record id: teacher::codenet_581213c2a14436a1_simple_seed::grounded_direct_v1
 * sample_id: codenet_581213c2a14436a1_simple_seed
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
void repair_row_holes(int i, int (*restrict p)[5]) {
    for (int j = 0; j < 5; ++j) {
        if (p[i][j] == -1) {
            int k = i;
            while (k > 0 && p[k][j] == -1) {
                --k;
            }
            int tmp = p[i][j];
            p[i][j] = p[k][j];
            p[k][j] = tmp;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void repair_row_holes(int i, int (*restrict p)[5])
{
    for (int j = 0; j < 5; ++j) {
        if (p[i][j] != -1) continue;

        int k = i;
        ptrdiff_t stride_bytes = -(ptrdiff_t)5 * (ptrdiff_t)sizeof(int);
        while (k > 0 && p[k][j] == -1) {
            size_t remaining = (size_t)k + 1;
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vint32m1_t vcol =
                __riscv_vlse32_v_i32m1((const int32_t *)&p[k][j], stride_bytes, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vcol, -1, vl);
            long pos = __riscv_vfirst_m_b32(m, vl);
            if (pos >= 0) {
                k -= (int)pos;
                break;
            }

            if (vl == remaining) {
                k = 0;
                break;
            }
            k -= (int)vl;
        }

        int tmp = p[i][j];
        p[i][j] = p[k][j];
        p[k][j] = tmp;
    }
}
