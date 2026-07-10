/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3567
 * Dataset record id: teacher::codenet_88aa71da52fab07b_simple_seed::grounded_direct_v1
 * sample_id: codenet_88aa71da52fab07b_simple_seed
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
int toInt(const char *num, int n, const int mcxi[256]) {
    int ret = 0;
    int index = 0;
    while (index < n) {
        if (num[index] - '0' > 9) {
            ret += mcxi[(unsigned char)num[index]];
        } else if (index + 1 < n) {
            ret += mcxi[(unsigned char)num[index + 1]] * (num[index] - '0');
            index++;
        }
        index++;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toInt(const char *num, int n, const int mcxi[256])
{
    int index = 0;

    int32_t contrib_buf[256];
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)256);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (index < n) {
        int m = 0;
        while (m < 256 && index < n) {
            int d = (int)num[index] - (int)'0';
            int contrib = 0;
            if (d > 9) {
                contrib = mcxi[(unsigned char)num[index]];
            } else if (index + 1 < n) {
                contrib = mcxi[(unsigned char)num[index + 1]] * d;
                index++;
            }
            index++;
            contrib_buf[m++] = (int32_t)contrib;
        }

        int pos = 0;
        while (pos < m) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - pos));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(contrib_buf + pos), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
            pos += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int32_t tmp[vlmax];
    __riscv_vse32_v_i32m1(tmp, vres, vlmax);
    return (int)tmp[0];
}
