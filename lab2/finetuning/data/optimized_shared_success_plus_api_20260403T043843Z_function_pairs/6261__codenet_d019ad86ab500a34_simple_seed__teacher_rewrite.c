/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6261
 * Dataset record id: teacher::codenet_d019ad86ab500a34_simple_seed::whitelist_strict_v1
 * sample_id: codenet_d019ad86ab500a34_simple_seed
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
int simple_seed(const char *s) {
    int p = 0;
    int res = 0;
    while (s[p] != '\0') {
        int n = 0;
        while (s[p] >= '0' && s[p] <= '9') {
            n *= 10;
            n += s[p] - '0';
            p++;
        }
        if (n == 0) n = 1;
        if (s[p] == '\0') break;
        char c = s[p];
        (void)c;
        res += n;
        p++;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *s)
{
    int p = 0;

    int32_t buf[256];
    int buf_count = 0;

    size_t vlmax32 = __riscv_vsetvl_e32m1((size_t)(sizeof(buf) / sizeof(buf[0])));
    size_t vlmax64 = __riscv_vsetvl_e64m2(vlmax32);
    vint64m2_t v_sum = __riscv_vmv_v_x_i64m2(0, vlmax64);

    for (;;) {
        if ((unsigned char)s[p] == (unsigned char)'\0') break;

        int n = 0;
        while ((unsigned char)s[p] >= (unsigned char)'0' && (unsigned char)s[p] <= (unsigned char)'9') {
            n *= 10;
            n += (int)((unsigned char)s[p] - (unsigned char)'0');
            p++;
        }
        if (n == 0) n = 1;
        if ((unsigned char)s[p] == (unsigned char)'\0') break;

        buf[buf_count++] = (int32_t)n;
        p++;

        if (buf_count == (int)(sizeof(buf) / sizeof(buf[0]))) {
            int i = 0;
            while (i < buf_count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_count - i));
                vint32m1_t v = __riscv_vle32_v_i32m1(buf + i, vl);
                vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                v_sum = __riscv_vadd_vv_i64m2(v_sum, v64, vl);
                i += (int)vl;
            }
            buf_count = 0;
        }
    }

    if (buf_count) {
        int i = 0;
        while (i < buf_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_count - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(buf + i, vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
            v_sum = __riscv_vadd_vv_i64m2(v_sum, v64, vl);
            i += (int)vl;
        }
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t v_red = __riscv_vredsum_vs_i64m2_i64m1(v_sum, v0, vlmax64);
    int64_t sum_lane = 0;
    __riscv_vse64_v_i64m1(&sum_lane, v_red, 1);
    return (int)sum_lane;
}
