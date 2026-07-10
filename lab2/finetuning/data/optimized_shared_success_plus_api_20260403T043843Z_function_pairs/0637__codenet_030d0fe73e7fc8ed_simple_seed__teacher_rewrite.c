/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0637
 * Dataset record id: teacher::codenet_030d0fe73e7fc8ed_simple_seed::grounded_direct_v1
 * sample_id: codenet_030d0fe73e7fc8ed_simple_seed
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
int build_mcxi_sum(const int a[4], const int b[4], int ans_keisu[4], char *out) {
    const char *mcxi = "mcxi";
    int carry = 0;
    int len = 0;
    int i;

    for (i = 3; i >= 0; --i) {
        int v = a[i] + b[i] + carry;
        ans_keisu[i] = v % 10;
        carry = v / 10;
    }

    for (i = 0; i < 4; ++i) {
        if (ans_keisu[i] == 0) {
            continue;
        }
        if (ans_keisu[i] > 1) {
            out[len++] = (char)('0' + ans_keisu[i]);
        }
        out[len++] = mcxi[i];
    }

    out[len] = '\0';
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_mcxi_sum(const int a[4], const int b[4], int ans_keisu[4], char *out)
{
    const char *mcxi = "mcxi";
    int len = 0;

    static const int32_t weights[4] = { 1000, 100, 10, 1 };
    const vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    int sum = 0;

    for (int idx = 0; idx < 4; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - idx));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + idx), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + idx), vl);
        vint32m1_t vw = __riscv_vle32_v_i32m1(weights + idx, vl);
        vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vb, vl);
        vint32m1_t vp = __riscv_vmul_vv_i32m1(vs, vw, vl);
        sum += __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vp, vzero1, vl));
        idx += (int)vl;
    }

    sum %= 10000;
    ans_keisu[0] = sum / 1000;
    sum %= 1000;
    ans_keisu[1] = sum / 100;
    sum %= 100;
    ans_keisu[2] = sum / 10;
    ans_keisu[3] = sum % 10;

    for (int i = 0; i < 4; ++i) {
        if (ans_keisu[i] == 0) {
            continue;
        }
        if (ans_keisu[i] > 1) {
            out[len++] = (char)('0' + ans_keisu[i]);
        }
        out[len++] = mcxi[i];
    }

    out[len] = '\0';
    return len;
}
