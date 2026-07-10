/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2419
 * Dataset record id: teacher::codenet_57b5626f2d3becb8_simple_seed::grounded_direct_v1
 * sample_id: codenet_57b5626f2d3becb8_simple_seed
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
int search(int h, int w, int *restrict c, void (*dfs)(int, int, int, int, int *restrict)) {
    int count = 0;
    const int total = h * w;
    for (int idx = 0; idx < total; ++idx) {
        if (c[idx] == 1) {
            const int i = idx / w;
            const int j = idx - i * w;
            dfs(j, i, w, h, c);
            count += 1;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(int h, int w, int *restrict c, void (*dfs)(int, int, int, int, int *restrict)) {
    int count = 0;
    const int total = h * w;
    if (total <= 0) return 0;

    for (int base = 0; base < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - base));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

        int pos = 0;
        while (pos < (int)vl) {
            vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(c + base), vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vc, 1, vl);
            if (pos != 0) {
                vbool32_t m_lt = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)pos, vl);
                vbool32_t m_ge = __riscv_vmnot_m_b32(m_lt, vl);
                m = __riscv_vmand_mm_b32(m, m_ge, vl);
            }

            long first = __riscv_vfirst_m_b32(m, vl);
            if (first < 0) {
                break;
            }

            const int cur = base + (int)first;
            const int i = cur / w;
            const int j = cur - i * w;
            dfs(j, i, w, h, c);
            count += 1;

            pos = (int)first + 1;
        }

        base += (int)vl;
    }

    return count;
}
