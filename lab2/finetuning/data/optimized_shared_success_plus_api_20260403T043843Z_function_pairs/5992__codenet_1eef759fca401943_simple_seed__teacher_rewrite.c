/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5992
 * Dataset record id: teacher::codenet_1eef759fca401943_simple_seed::whitelist_strict_v1
 * sample_id: codenet_1eef759fca401943_simple_seed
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
int sti(const char *input, int n, const int m[256]) {
    int num = 0;
    for (int i = 0; i < n; ++i) {
        unsigned char ch = (unsigned char)input[i];
        if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')) {
            num += m[ch];
        } else {
            int a = (ch >= '0' && ch <= '9') ? (ch - '0') : 0;
            num += a * m[(unsigned char)input[i + 1]];
            ++i;
        }
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sti(const char *input, int n, const int m[256])
{
    enum { BUF_SZ = 256 };

    int32_t buf[BUF_SZ];
    int buf_count = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)BUF_SZ);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        unsigned char ch = (unsigned char)input[i];
        int addend;
        if ((ch >= (unsigned char)'A' && ch <= (unsigned char)'Z') ||
            (ch >= (unsigned char)'a' && ch <= (unsigned char)'z')) {
            addend = m[ch];
            i += 1;
        } else {
            int a = (ch >= (unsigned char)'0' && ch <= (unsigned char)'9') ? (int)(ch - (unsigned char)'0') : 0;
            unsigned char nextch = (unsigned char)input[i + 1];
            addend = a * m[nextch];
            i += 2;
        }

        buf[buf_count++] = (int32_t)addend;

        if (buf_count == BUF_SZ) {
            for (int j = 0; j < BUF_SZ; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(BUF_SZ - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(buf + j, vl);
                vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
                j += (int)vl;
            }
            buf_count = 0;
        }
    }

    for (int j = 0; j < buf_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(buf_count - j));
        vint32m1_t v = __riscv_vle32_v_i32m1(buf + j, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
        j += (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
