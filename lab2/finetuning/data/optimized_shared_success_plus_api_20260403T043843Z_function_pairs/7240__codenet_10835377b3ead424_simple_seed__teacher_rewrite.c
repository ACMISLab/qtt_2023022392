/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7240
 * Dataset record id: teacher::codenet_10835377b3ead424_simple_seed::grounded_direct_v1
 * sample_id: codenet_10835377b3ead424_simple_seed
 * split: test
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int find_target_distance_sum(const char *c, const int *d, int n, int m) {
    int ans = 0;
    char target = (char)('0' + m);
    for (int i = 0; i < n; ++i) {
        if (c[i] == target) {
            ans += d[i];
            break;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_target_distance_sum(const char *c, const int *d, int n, int m)
{
    uint8_t target = (uint8_t)('0' + m);
    if (n <= 0) return 0;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vc = __riscv_vle8_v_u8m1((const uint8_t *)(c + i), vl);
        vbool8_t m_eq = __riscv_vmseq_vx_u8m1_b8(vc, target, vl);

        long first = __riscv_vfirst_m_b8(m_eq, vl);
        if (first >= 0) {
            return d[i + (int)first];
        }

        i += (int)vl;
    }

    return 0;
}
