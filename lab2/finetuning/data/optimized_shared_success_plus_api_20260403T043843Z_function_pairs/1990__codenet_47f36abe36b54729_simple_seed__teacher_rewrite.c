/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1990
 * Dataset record id: teacher::codenet_47f36abe36b54729_simple_seed::grounded_direct_v1
 * sample_id: codenet_47f36abe36b54729_simple_seed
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
void fill_comb3_prefix(int *p, int size) {
    for (int i = 0; i <= size; ++i) {
        p[i] = i * (i + 1) * (i + 2) / 6;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_comb3_prefix(int *p, int size)
{
    if (size < 0) return;

    static const int32_t k_tab[64] = {
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 28, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 38, 39,
        40, 41, 42, 43, 44, 45, 46, 47,
        48, 49, 50, 51, 52, 53, 54, 55,
        56, 57, 58, 59, 60, 61, 62, 63
    };
    static const int32_t t2_tab[64] = {
        0, 0, 1, 3, 6, 10, 15, 21,
        28, 36, 45, 55, 66, 78, 91, 105,
        120, 136, 153, 171, 190, 210, 231, 253,
        276, 300, 325, 351, 378, 406, 435, 465,
        496, 528, 561, 595, 630, 666, 703, 741,
        780, 820, 861, 903, 946, 990, 1035, 1081,
        1128, 1176, 1225, 1275, 1326, 1378, 1431, 1485,
        1540, 1596, 1653, 1711, 1770, 1830, 1891, 1953
    };
    static const int32_t t3_tab[64] = {
        0, 0, 0, 1, 4, 10, 20, 35,
        56, 84, 120, 165, 220, 286, 364, 455,
        560, 680, 816, 969, 1140, 1330, 1540, 1771,
        2024, 2300, 2600, 2925, 3276, 3654, 4060, 4495,
        4960, 5456, 5984, 6545, 7140, 7770, 8436, 9139,
        9880, 10660, 11480, 12341, 13244, 14190, 15180, 16215,
        17296, 18424, 19600, 20825, 22100, 23426, 24804, 26235,
        27720, 29260, 30856, 32509, 34220, 35990, 37820, 39711
    };

    int32_t *out = (int32_t *)p;
    size_t remaining = (size_t)size + 1u;
    size_t idx = 0;

    int32_t a = 0;
    int32_t b = 1;
    int32_t c = 2;

    while (remaining) {
        size_t chunk = remaining < (size_t)64 ? remaining : (size_t)64;
        size_t vl = __riscv_vsetvl_e32m4(chunk);

        vint32m4_t vk = __riscv_vle32_v_i32m4(k_tab, vl);
        vint32m4_t vt2 = __riscv_vle32_v_i32m4(t2_tab, vl);
        vint32m4_t vt3 = __riscv_vle32_v_i32m4(t3_tab, vl);

        vint32m4_t vout = __riscv_vmul_vx_i32m4(vk, b, vl);
        vout = __riscv_vadd_vv_i32m4(vout, __riscv_vmul_vx_i32m4(vt2, c, vl), vl);
        vout = __riscv_vadd_vv_i32m4(vout, vt3, vl);
        vout = __riscv_vadd_vx_i32m4(vout, a, vl);

        __riscv_vse32_v_i32m4(out + idx, vout, vl);

        int64_t k = (int64_t)vl;
        int64_t t2 = (k * (k - 1)) / 2;
        int64_t t3 = (k * (k - 1) * (k - 2)) / 6;

        int64_t a_next = (int64_t)a + k * (int64_t)b + t2 * (int64_t)c + t3;
        int64_t b_next = (int64_t)b + k * (int64_t)c + t2;
        int64_t c_next = (int64_t)c + k;

        a = (int32_t)a_next;
        b = (int32_t)b_next;
        c = (int32_t)c_next;

        idx += vl;
        remaining -= vl;
    }
}
