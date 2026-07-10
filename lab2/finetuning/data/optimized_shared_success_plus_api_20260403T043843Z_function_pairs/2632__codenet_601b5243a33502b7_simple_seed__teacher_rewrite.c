/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2632
 * Dataset record id: teacher::codenet_601b5243a33502b7_simple_seed::grounded_direct_v1
 * sample_id: codenet_601b5243a33502b7_simple_seed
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
int compute_score(int W, int H, const unsigned char *restrict marked, const int *restrict stage, int *restrict freq) {
    for (int k = 0; k < 10; ++k) {
        freq[k] = 0;
    }

    int n = W * H;
    for (int i = 0; i < n; ++i) {
        int m = marked[i] != 0;
        int s = stage[i];
        freq[s] += m;
    }

    int res = 0;
    for (int k = 0; k < 10; ++k) {
        res += freq[k];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_score(int W, int H, const unsigned char *restrict marked, const int *restrict stage, int *restrict freq)
{
    for (int k = 0; k < 10; ++k) {
        freq[k] = 0;
    }

    int n = W * H;
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);

    vuint32m1_t c0 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t c1 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t c2 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t c3 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t c4 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t c5 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t c6 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t c7 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t c8 = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t c9 = __riscv_vmv_v_x_u32m1(0u, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(stage + i), vl);

        vuint8mf4_t vm8 = __riscv_vle8_v_u8mf4((const uint8_t *)(marked + i), vl);
        vuint16mf2_t vm16 = __riscv_vzext_vf2_u16mf2(vm8, vl);
        vuint32m1_t vm32 = __riscv_vzext_vf2_u32m1(vm16, vl);
        vbool32_t m_marked = __riscv_vmsne_vx_u32m1_b32(vm32, 0u, vl);

        vbool32_t m;

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 0, vl), vl);
        c0 = __riscv_vadd_vx_u32m1_m(m, c0, 1u, vl);

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 1, vl), vl);
        c1 = __riscv_vadd_vx_u32m1_m(m, c1, 1u, vl);

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 2, vl), vl);
        c2 = __riscv_vadd_vx_u32m1_m(m, c2, 1u, vl);

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 3, vl), vl);
        c3 = __riscv_vadd_vx_u32m1_m(m, c3, 1u, vl);

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 4, vl), vl);
        c4 = __riscv_vadd_vx_u32m1_m(m, c4, 1u, vl);

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 5, vl), vl);
        c5 = __riscv_vadd_vx_u32m1_m(m, c5, 1u, vl);

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 6, vl), vl);
        c6 = __riscv_vadd_vx_u32m1_m(m, c6, 1u, vl);

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 7, vl), vl);
        c7 = __riscv_vadd_vx_u32m1_m(m, c7, 1u, vl);

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 8, vl), vl);
        c8 = __riscv_vadd_vx_u32m1_m(m, c8, 1u, vl);

        m = __riscv_vmand_mm_b32(m_marked, __riscv_vmseq_vx_i32m1_b32(vs, 9, vl), vl);
        c9 = __riscv_vadd_vx_u32m1_m(m, c9, 1u, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);

    freq[0] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c0, vzero, vlmax));
    freq[1] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c1, vzero, vlmax));
    freq[2] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c2, vzero, vlmax));
    freq[3] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c3, vzero, vlmax));
    freq[4] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c4, vzero, vlmax));
    freq[5] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c5, vzero, vlmax));
    freq[6] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c6, vzero, vlmax));
    freq[7] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c7, vzero, vlmax));
    freq[8] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c8, vzero, vlmax));
    freq[9] = (int)__riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(c9, vzero, vlmax));

    int res = 0;
    for (int k = 0; k < 10; ++k) {
        res += freq[k];
    }
    return res;
}
