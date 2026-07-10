/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5952
 * Dataset record id: teacher::codenet_ff0af38ffb156e90_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff0af38ffb156e90_simple_seed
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
int mtoi(const char *s, const char *mcxi, const int *ten){
    int res = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        int mult = 1;
        char sym = s[i];
        if (s[i] >= '0' && s[i] <= '9' && s[i + 1] != '\0') {
            mult = s[i] - '0';
            sym = s[i + 1];
            ++i;
        }
        int pos = 0;
        while (mcxi[pos] != '\0' && mcxi[pos] != sym) {
            ++pos;
        }
        res += mult * ten[pos + 1];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mtoi(const char *s, const char *mcxi, const int *ten)
{
    int n = 0;
    while (s[n] != '\0') ++n;
    if (n == 0) return 0;

    int32_t contrib_vla[n];
    int k = 0;

    for (int i = 0; i < n; ++i) {
        int mult = 1;
        char sym = s[i];
        if (s[i] >= '0' && s[i] <= '9' && (i + 1) < n) {
            mult = s[i] - '0';
            sym = s[i + 1];
            ++i;
        }
        int pos = 0;
        while (mcxi[pos] != '\0' && mcxi[pos] != sym) {
            ++pos;
        }
        contrib_vla[k++] = (int32_t)(mult * ten[pos + 1]);
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)k);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

    int j = 0;
    for (; j + (int)vl <= k; j += (int)vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(contrib_vla + j), vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
    }

    int32_t tail_sum = 0;
    for (; j < k; ++j) {
        tail_sum += contrib_vla[j];
    }

    vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, acc0, vl);
    int32_t out[1];
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(out, red, vl1);
    return (int)(out[0] + tail_sum);
}
