/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2200
 * Dataset record id: teacher::codenet_500b1bcff597aeba_simple_seed::grounded_direct_v1
 * sample_id: codenet_500b1bcff597aeba_simple_seed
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
int deco(const char *t, const char x[4], const int y[4]) {
    int ret = 0;
    int tt = 1;
    for (int i = 0; t[i] != '\0'; ++i) {
        int f = -1;
        for (int j = 0; j < 4; ++j) {
            if (t[i] == x[j]) {
                f = j;
                break;
            }
        }
        if (f == -1) {
            tt = t[i] - '0';
        } else {
            ret += tt * y[f];
            tt = 1;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int deco(const char *t, const char x[4], const int y[4])
{
    size_t vl4 = __riscv_vsetvl_e8m1((size_t)4);
    vint8m1_t vx = __riscv_vle8_v_i8m1(x, vl4);

    int ret = 0;
    int tt = 1;

    for (int i = 0; t[i] != '\0'; ++i) {
        int8_t ch = (int8_t)t[i];
        vint8m1_t vch = __riscv_vmv_v_x_i8m1(ch, vl4);
        vbool8_t m = __riscv_vmseq_vv_i8m1_b8(vch, vx, vl4);
        long f = __riscv_vfirst_m_b8(m, vl4);

        if (f < 0) {
            tt = (int)(ch - (int8_t)'0');
        } else {
            ret += tt * y[f];
            tt = 1;
        }
    }

    return ret;
}
