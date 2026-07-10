/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0767
 * Dataset record id: teacher::codenet_0f4ffbae4b29d764_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f4ffbae4b29d764_simple_seed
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
int parse_int_simple(const char *s, int *pos){
    int ret = 0;
    int c;
    int neg = 0;
    c = s[*pos];
    while (c != '\0' && (c < '0' || c > '9')) {
        if (c == '-') neg = 1;
        (*pos)++;
        c = s[*pos];
    }
    while (c >= '0' && c <= '9') {
        ret *= 10;
        ret += c - '0';
        (*pos)++;
        c = s[*pos];
    }
    return neg ? -ret : ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>
#include <stdint.h>

int parse_int_simple(const char *s, int *pos)
{
    int neg = 0;
    int c = s[*pos];

    while (c != '\0' && (c < '0' || c > '9')) {
        if (c == '-') neg = 1;
        (*pos)++;
        c = s[*pos];
    }

    const char *digits = s + *pos;
    int len = 0;
    while (digits[len] >= '0' && digits[len] <= '9') len++;
    *pos += len;

    if (len <= 0) return 0;

    if (len > 19) {
        int ret = 0;
        for (int i = 0; i < len; i++) {
            ret *= 10;
            ret += (int)(digits[i] - '0');
        }
        return neg ? -ret : ret;
    }

    static const uint64_t pow10_u64[20] = {
        1ULL,
        10ULL,
        100ULL,
        1000ULL,
        10000ULL,
        100000ULL,
        1000000ULL,
        10000000ULL,
        100000000ULL,
        1000000000ULL,
        10000000000ULL,
        100000000000ULL,
        1000000000000ULL,
        10000000000000ULL,
        100000000000000ULL,
        1000000000000000ULL,
        10000000000000000ULL,
        100000000000000000ULL,
        1000000000000000000ULL,
        10000000000000000000ULL,
    };

    uint64_t digits_u64[len];
    uint64_t weights_u64[len];
    for (int i = 0; i < len; i++) {
        digits_u64[i] = (uint64_t)(uint8_t)(digits[i] - '0');
        weights_u64[i] = pow10_u64[len - 1 - i];
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0, vlmax);

    size_t i = 0;
    while (i < (size_t)len) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)len - i);
        vuint64m1_t vd = __riscv_vle64_v_u64m1(digits_u64 + i, vl);
        vuint64m1_t vw = __riscv_vle64_v_u64m1(weights_u64 + i, vl);
        vuint64m1_t vprod = __riscv_vmul_vv_u64m1(vd, vw, vl);
        vacc = __riscv_vadd_vv_u64m1(vacc, vprod, vl);
        i += vl;
    }

    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m1_u64m1(vacc, vzero, vlmax);
    uint64_t sum = __riscv_vmv_x_s_u64m1_u64(vred);
    int ret = (int)sum;
    return neg ? -ret : ret;
}
