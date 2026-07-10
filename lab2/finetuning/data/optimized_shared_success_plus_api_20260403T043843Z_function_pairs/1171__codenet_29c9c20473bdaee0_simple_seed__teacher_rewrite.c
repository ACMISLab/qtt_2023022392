/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1171
 * Dataset record id: teacher::codenet_29c9c20473bdaee0_simple_seed::grounded_direct_v1
 * sample_id: codenet_29c9c20473bdaee0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int find_first_nonzero_row(const int *restrict m, int n, int cols, int j) {
    int down = 0;
    int now = 0;
    while (now < n && m[now * cols + j] == 0) {
        ++now;
    }
    down = (now < n) ? now : down;
    return down;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_first_nonzero_row(const int *restrict m, int n, int cols, int j)
{
    int now = 0;
    while (now < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - now));
        const int idx = now * cols + j;
        const int32_t *base = (const int32_t *)(m + idx);
        const ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);

        const vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride, vl);
        const vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        const long first = __riscv_vfirst_m_b32(m_nz, vl);
        if (first >= 0) {
            return now + (int)first;
        }
        now += (int)vl;
    }
    return 0;
}
