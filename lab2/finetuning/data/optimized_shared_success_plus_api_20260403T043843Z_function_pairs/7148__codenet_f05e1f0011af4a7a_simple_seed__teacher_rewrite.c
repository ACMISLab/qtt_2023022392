/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7148
 * Dataset record id: teacher::codenet_f05e1f0011af4a7a_simple_seed::grounded_direct_v1
 * sample_id: codenet_f05e1f0011af4a7a_simple_seed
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
int simple_seed_step(int n, int head, int *restrict sum, _Bool *restrict flg) {
    if (head > n / 2) {
        ++(*sum);
    }
    for (int i = 1; i * head <= n; ++i) {
        flg[i * head - 1] = 1;
    }
    while (head <= n && flg[head - 1]) {
        ++head;
    }
    return head;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_step(int n, int head, int *restrict sum, _Bool *restrict flg)
{
    if (head > n / 2) {
        ++(*sum);
    }

    for (int i = 1; i * head <= n; ++i) {
        flg[i * head - 1] = 1;
    }

    if (head <= n) {
        int idx = head - 1;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(n - idx));
            const uint8_t *p = (const uint8_t *)(const void *)(flg + idx);
            vuint8m8_t v = __riscv_vle8_v_u8m8(p, vl);

            vbool1_t m0 = __riscv_vmseq_vx_u8m8_b1(v, 0, vl);
            long off = __riscv_vfirst_m_b1(m0, vl);
            if (off >= 0) {
                return idx + (int)off + 1;
            }
            idx += (int)vl;
        }

        head = n + 1;
    }

    return head;
}
