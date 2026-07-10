/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0817
 * Dataset record id: teacher::codenet_123a82d4cd0157ee_simple_seed::grounded_direct_v1
 * sample_id: codenet_123a82d4cd0157ee_simple_seed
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
int mcxi_to_int(const char *s, const char *mcxi) {
    int ret = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int a = 1;
        if (s[i] >= '2' && s[i] <= '9' && s[i + 1] != '\0') {
            a = s[i] - '0';
            ++i;
        }
        int tmp = 1000;
        for (int j = 0; j < 4; ++j) {
            if (s[i] == mcxi[j]) {
                ret += a * tmp;
            }
            tmp /= 10;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mcxi_to_int(const char *s, const char *mcxi)
{
    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }

    int32_t contrib_vla[len > 0 ? len : 1];
    int contrib_n = 0;

    for (int i = 0; i < len; ++i) {
        int a = 1;
        char c = s[i];

        if (c >= '2' && c <= '9' && (i + 1) < len) {
            a = (int)(c - '0');
            ++i;
            c = s[i];
        }

        int add = 0;
        if (c == mcxi[0]) add += a * 1000;
        if (c == mcxi[1]) add += a * 100;
        if (c == mcxi[2]) add += a * 10;
        if (c == mcxi[3]) add += a;

        if (add != 0) {
            contrib_vla[contrib_n++] = (int32_t)add;
        }
    }

    if (contrib_n <= 0) {
        return 0;
    }

    const size_t vl_acc = __riscv_vsetvl_e32m1((size_t)contrib_n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    int idx = 0;
    while (idx < contrib_n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(contrib_n - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(contrib_vla + idx), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        idx += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vl_acc);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_acc);

    int32_t lane0 = 0;
    __riscv_vse32_v_i32m1(&lane0, red, (size_t)1);
    return (int)lane0;
}
