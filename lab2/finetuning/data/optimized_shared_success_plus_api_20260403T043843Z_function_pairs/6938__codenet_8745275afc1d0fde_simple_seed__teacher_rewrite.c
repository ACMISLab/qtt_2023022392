/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6938
 * Dataset record id: teacher::codenet_8745275afc1d0fde_simple_seed::grounded_direct_v1
 * sample_id: codenet_8745275afc1d0fde_simple_seed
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
int fiset(const char *restrict a, int n_a, const char *restrict b, int n_b,
          char *restrict out_ab, char *restrict out_ba) {
    for (int i = 0; i < 2; ++i) {
        const char *first = (i == 0) ? a : b;
        const char *second = (i == 0) ? b : a;
        int n_first = (i == 0) ? n_a : n_b;
        int n_second = (i == 0) ? n_b : n_a;
        char *dst = (i == 0) ? out_ab : out_ba;
        int total = n_first + n_second;

        for (int k = 0; k < total; ++k) {
            int in_first = (k < n_first);
            int idx = in_first ? k : (k - n_first);
            dst[k] = in_first ? first[idx] : second[idx];
        }
        dst[total] = '\0';
    }

    int total = n_a + n_b;
    int diff = 0;
    for (int k = 0; k < total; ++k) {
        diff |= (out_ab[k] != out_ba[k]);
    }
    return 1 + (diff != 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fiset(const char *restrict a, int n_a, const char *restrict b, int n_b, char *restrict out_ab, char *restrict out_ba)
{
    for (int i = 0; i < 2; ++i) {
        const char *first = (i == 0) ? a : b;
        const char *second = (i == 0) ? b : a;
        int n_first = (i == 0) ? n_a : n_b;
        int n_second = (i == 0) ? n_b : n_a;
        char *dst = (i == 0) ? out_ab : out_ba;

        int total = n_first + n_second;

        {
            const uint8_t *src = (const uint8_t *)first;
            uint8_t *d = (uint8_t *)dst;
            int len = n_first;

            for (int k = 0; k < len; ) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(len - k));
                vuint8m8_t v = __riscv_vle8_v_u8m8(src + (size_t)k, vl);
                __riscv_vse8_v_u8m8(d + (size_t)k, v, vl);
                k += (int)vl;
            }
        }

        {
            const uint8_t *src = (const uint8_t *)second;
            uint8_t *d = (uint8_t *)(dst + n_first);
            int len = n_second;

            for (int k = 0; k < len; ) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(len - k));
                vuint8m8_t v = __riscv_vle8_v_u8m8(src + (size_t)k, vl);
                __riscv_vse8_v_u8m8(d + (size_t)k, v, vl);
                k += (int)vl;
            }
        }

        dst[total] = '\0';
    }

    int total = n_a + n_b;
    if (total <= 0) {
        return 1;
    }

    size_t total_u = (size_t)total;
    size_t vlmax = __riscv_vsetvl_e8m8((size_t)-1);
    vuint8m8_t vmaxv = __riscv_vmv_v_x_u8m8(0, vlmax);

    size_t k = 0;
    for (; k + vlmax <= total_u; k += vlmax) {
        vuint8m8_t v1 = __riscv_vle8_v_u8m8((const uint8_t *)out_ab + k, vlmax);
        vuint8m8_t v2 = __riscv_vle8_v_u8m8((const uint8_t *)out_ba + k, vlmax);
        vuint8m8_t vx = __riscv_vxor_vv_u8m8(v1, v2, vlmax);
        vmaxv = __riscv_vmaxu_vv_u8m8(vmaxv, vx, vlmax);
    }

    int diff = 0;
    for (; k < total_u; ++k) {
        diff |= (out_ab[k] != out_ba[k]);
    }

    vuint8m1_t vinit = __riscv_vmv_v_x_u8m1(0, 1);
    vuint8m1_t vred = __riscv_vredmaxu_vs_u8m8_u8m1(vmaxv, vinit, vlmax);
    diff |= (__riscv_vmv_x_s_u8m1_u8(vred) != 0);

    return 1 + (diff != 0);
}
