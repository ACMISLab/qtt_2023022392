/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1895
 * Dataset record id: teacher::codenet_440b76fc783c5781_simple_seed::grounded_direct_v1
 * sample_id: codenet_440b76fc783c5781_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int mcxiToInt(const char *mcxi) {
    int ret = 0;
    for (int j = 0; mcxi[j] != '\0'; ++j) {
        char ch = mcxi[j];
        int a = ((ch == 'm') || (ch == 'M')) * 1000
              + ((ch == 'c') || (ch == 'C')) * 100
              + ((ch == 'x') || (ch == 'X')) * 10
              + ((ch == 'i') || (ch == 'I'));
        int b = 1;
        if (j > 0 && mcxi[j - 1] >= '0' && mcxi[j - 1] <= '9') {
            b = mcxi[j - 1] - '0';
        }
        ret += a * b;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mcxiToInt(const char *mcxi)
{
    int n = 0;
    while (mcxi[n] != '\0') {
        ++n;
    }
    if (n <= 0) {
        return 0;
    }

    int32_t tmp[n];
    for (int j = 0; j < n; ++j) {
        char ch = mcxi[j];
        int a = ((ch == 'm') || (ch == 'M')) * 1000
              + ((ch == 'c') || (ch == 'C')) * 100
              + ((ch == 'x') || (ch == 'X')) * 10
              + ((ch == 'i') || (ch == 'I'));
        int b = 1;
        if (j > 0) {
            char prev = mcxi[j - 1];
            if (prev >= '0' && prev <= '9') {
                b = (int)(prev - '0');
            }
        }
        tmp[j] = (int32_t)(a * b);
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + i), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out[1];
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(out, vred, vl1);
    return (int)out[0];
}
