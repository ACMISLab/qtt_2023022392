/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6962
 * Dataset record id: teacher::codenet_9528fb8095fd6dd4_simple_seed::grounded_direct_v1
 * sample_id: codenet_9528fb8095fd6dd4_simple_seed
 * split: val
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
int encode(const char *str) {
    int ret = 0;
    for (int i = 0; str[i] != '\0'; ++i) {
        char c = str[i];
        int mul = 1;
        if (c >= '0' && c <= '9' && str[i + 1] != '\0') {
            mul = c - '0';
            c = str[++i];
        }

        int v = 0;
        if (c >= '0' && c <= '9') {
            v = c - '0';
        } else if (c >= 'a' && c <= 'z') {
            v = c - 'a' + 1;
        } else if (c >= 'A' && c <= 'Z') {
            v = c - 'A' + 1;
        }

        ret += mul * v;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int encode(const char *str)
{
    int ret = 0;
    int32_t buf[256];
    int buf_count = 0;

    for (int i = 0; str[i] != '\0'; ++i) {
        char c = str[i];
        int mul = 1;
        if (c >= '0' && c <= '9' && str[i + 1] != '\0') {
            mul = (int)(c - '0');
            c = str[++i];
        }

        int v = 0;
        if (c >= '0' && c <= '9') {
            v = (int)(c - '0');
        } else if (c >= 'a' && c <= 'z') {
            v = (int)(c - 'a') + 1;
        } else if (c >= 'A' && c <= 'Z') {
            v = (int)(c - 'A') + 1;
        }

        buf[buf_count++] = (int32_t)(mul * v);

        if (buf_count == 256) {
            size_t vl0 = __riscv_vsetvl_e32m1((size_t)256);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

            for (int j = 0; j < 256; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - j));
                vint32m1_t vx = __riscv_vle32_v_i32m1(buf + j, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vx, vl);
                j += (int)vl;
            }

            __riscv_vsetvl_e32m1(vl0);
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl0);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vl0);
            int32_t block_sum = 0;
            size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
            __riscv_vse32_v_i32m1(&block_sum, vsum, vl1);
            ret += (int)block_sum;
            buf_count = 0;
        }
    }

    if (buf_count) {
        size_t vl0 = __riscv_vsetvl_e32m1((size_t)buf_count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

        for (int j = 0; j < buf_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_count - j));
            vint32m1_t vx = __riscv_vle32_v_i32m1(buf + j, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vx, vl);
            j += (int)vl;
        }

        __riscv_vsetvl_e32m1(vl0);
        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl0);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vl0);
        int32_t tail_sum = 0;
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&tail_sum, vsum, vl1);
        ret += (int)tail_sum;
    }

    return ret;
}
