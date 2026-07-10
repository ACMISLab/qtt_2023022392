/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4842
 * Dataset record id: teacher::codenet_bd89db15862e5e7e_variant_b::grounded_direct_v1
 * sample_id: codenet_bd89db15862e5e7e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int verify_internal_even_degrees_blocked(int n, const unsigned char adj[n][n], int v, int w, int block_size) {
    if (n <= 0 || v < 0 || w < 0 || v >= n || w >= n || v == w) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 16;
    }

    for (int x = 0; x < n; ++x) {
        if (x == v || x == w) {
            continue;
        }

        int degree = 0;
        for (int col_block = 0; col_block < n; col_block += block_size) {
            int block_end = col_block + block_size;
            if (block_end > n) {
                block_end = n;
            }
            for (int y = col_block; y < block_end; ++y) {
                degree += (adj[x][y] != 0);
            }
        }

        if ((degree & 1) != 0) {
            return 0;
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int verify_internal_even_degrees_blocked(int n, const unsigned char adj[n][n], int v, int w, int block_size)
{
    if (n <= 0 || v < 0 || w < 0 || v >= n || w >= n || v == w) {
        return 0;
    }
    if (block_size <= 0) {
        block_size = 16;
    }

    (void)block_size;

    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e8m1(n_u);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    const vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vlmax);

    for (int x = 0; x < n; ++x) {
        if (x == v || x == w) {
            continue;
        }

        vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
        const uint8_t *rowp = (const uint8_t *)(const void *)adj[x];

        for (size_t i = 0; i < n_u; i += vlmax) {
            size_t rem = n_u - i;
            vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);

            vuint8m1_t v = __riscv_vle8_v_u8m1_m(m_act, rowp + i, vlmax);
            v = __riscv_vmerge_vxm_u8m1(v, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

            vbool8_t m_nz = __riscv_vmsne_vx_u8m1_b8(v, 0, vlmax);
            vacc = __riscv_vadd_vv_i32m4_m(m_nz, vacc, vone, vlmax);
        }

        vint32m1_t init = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, init, vlmax);
        int degree = __riscv_vmv_x_s_i32m1_i32(red);

        if ((degree & 1) != 0) {
            return 0;
        }
    }

    return 1;
}
