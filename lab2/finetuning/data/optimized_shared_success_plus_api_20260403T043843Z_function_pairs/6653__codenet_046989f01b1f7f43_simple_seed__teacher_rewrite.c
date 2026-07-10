/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6653
 * Dataset record id: teacher::codenet_046989f01b1f7f43_simple_seed::grounded_direct_v1
 * sample_id: codenet_046989f01b1f7f43_simple_seed
 * split: val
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
int solve(char *f, int rows, int cols) {
    int pos = -1;
    int total = rows * cols;
    for (int k = 0; k < total; ++k) {
        if (f[k] == '@') {
            pos = k;
            f[k] = '.';
        }
    }
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(char *f, int rows, int cols)
{
    int pos = -1;
    int total = rows * cols;
    if (total <= 0) return -1;

    int end = total;
    while (end > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)end);
        end -= (int)vl;

        int8_t *ptr = (int8_t *)f + end;
        vint8m1_t v = __riscv_vle8_v_i8m1((const int8_t *)ptr, vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(v, (int8_t)'@', vl);

        if (pos < 0) {
            unsigned long cnt = __riscv_vcpop_m_b8(m, vl);
            if (cnt) {
                for (size_t j = vl; j > 0; --j) {
                    if (ptr[j - 1] == (int8_t)'@') {
                        pos = end + (int)(j - 1);
                        break;
                    }
                }
            }
        }

        vint8m1_t out = __riscv_vmerge_vxm_i8m1(v, (int8_t)'.', m, vl);
        __riscv_vse8_v_i8m1(ptr, out, vl);
    }

    return pos;
}
