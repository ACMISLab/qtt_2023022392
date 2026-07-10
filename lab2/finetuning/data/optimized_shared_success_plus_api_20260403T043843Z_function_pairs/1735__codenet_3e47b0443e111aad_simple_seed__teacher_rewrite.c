/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1735
 * Dataset record id: teacher::codenet_3e47b0443e111aad_simple_seed::grounded_direct_v1
 * sample_id: codenet_3e47b0443e111aad_simple_seed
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
int roma_value_from_string(const char *s, const char *roma) {
    int res = 0;
    for (int i = 0, t = 1; i < 4; ++i, t *= 10) {
        int k = -1;
        for (int j = 0; s[j] != '\0'; ++j) {
            if (s[j] == roma[i]) {
                k = j;
                break;
            }
        }
        if (k != -1) {
            if (k == 0 || !(s[k - 1] >= '0' && s[k - 1] <= '9'))
                res += t;
            else
                res += t * (s[k - 1] - '0');
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int roma_value_from_string(const char *s, const char *roma)
{
    int32_t contrib[4];
    contrib[0] = 0;
    contrib[1] = 0;
    contrib[2] = 0;
    contrib[3] = 0;

    for (int i = 0, t = 1; i < 4; ++i, t *= 10) {
        int k = -1;
        for (int j = 0; s[j] != '\0'; ++j) {
            if (s[j] == roma[i]) {
                k = j;
                break;
            }
        }
        if (k != -1) {
            if (k == 0 || !(s[k - 1] >= '0' && s[k - 1] <= '9'))
                contrib[i] = (int32_t)t;
            else
                contrib[i] = (int32_t)(t * (s[k - 1] - '0'));
        }
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)4);
    vint32m1_t v = __riscv_vle32_v_i32m1(contrib, vl);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(v, acc, vl);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, sumv, (size_t)1);
    return (int)out;
}
