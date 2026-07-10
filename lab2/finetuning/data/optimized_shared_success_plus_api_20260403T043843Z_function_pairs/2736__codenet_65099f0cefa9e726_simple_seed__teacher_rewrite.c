/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2736
 * Dataset record id: teacher::codenet_65099f0cefa9e726_simple_seed::grounded_direct_v1
 * sample_id: codenet_65099f0cefa9e726_simple_seed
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
char *simple_seed(int n, const char roma[4], char *out)
{
    char *p = out;
    int place = 1000;
    for (int i = 3; i >= 0; --i, place /= 10) {
        int r = (n / place) % 10;
        if (r == 1) {
            *p++ = roma[i];
        } else if (r > 1) {
            *p++ = (char)('0' + r);
            *p++ = roma[i];
        }
    }
    *p = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * simple_seed(int n, const char roma[4], char *out)
{
    char *p = out;

    int8_t rvals[4];
    int8_t emit[4];

    int place = 1000;
    for (int i = 3; i >= 0; --i, place /= 10) {
        int r = (n / place) % 10;
        rvals[i] = (int8_t)r;
        emit[i] = (int8_t)((r == 1) ? 1 : (r > 1) ? 2 : 0);
    }

    int8_t digits[4];
    {
        size_t vl = __riscv_vsetvl_e8m1((size_t)4);
        vint8m1_t vr = __riscv_vle8_v_i8m1((const int8_t *)rvals, vl);
        vint8m1_t vd = __riscv_vadd_vx_i8m1(vr, (int8_t)'0', vl);
        __riscv_vse8_v_i8m1((int8_t *)digits, vd, vl);
    }

    for (int i = 3; i >= 0; --i) {
        if (emit[i] == 1) {
            *p++ = roma[i];
        } else if (emit[i] == 2) {
            *p++ = (char)digits[i];
            *p++ = roma[i];
        }
    }

    *p = '\0';
    return out;
}
