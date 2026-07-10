/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5065
 * Dataset record id: teacher::codenet_c6d515d35648f221_variant_b::grounded_direct_v1
 * sample_id: codenet_c6d515d35648f221_variant_b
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
int bfs_region_from_seed(const int *matrix, int rows, int cols, int seed_row, int seed_col,
                         int *visited_from, int *steps, int *queue) {
    if (!matrix || !visited_from || !steps || !queue || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        visited_from[i] = -1;
        steps[i] = -1;
    }

    if (seed_row < 0 || seed_row >= rows || seed_col < 0 || seed_col >= cols) {
        return 0;
    }

    int seed = seed_row * cols + seed_col;
    if (matrix[seed] == 0) {
        return 0;
    }

    visited_from[seed] = seed;
    steps[seed] = 0;

    int head = 0;
    int tail = 0;
    queue[tail++] = seed;

    while (head < tail) {
        int cur = queue[head++];
        int r = cur / cols;
        int c = cur - r * cols;

        for (int k = 0; k < 4; ++k) {
            int nr = r;
            int nc = c;
            if (k == 0) nr = r - 1;
            else if (k == 1) nr = r + 1;
            else if (k == 2) nc = c - 1;
            else nc = c + 1;

            if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
                continue;
            }

            int nxt = nr * cols + nc;
            if (matrix[nxt] == 0 || visited_from[nxt] != -1) {
                continue;
            }

            visited_from[nxt] = cur;
            steps[nxt] = steps[cur] + 1;
            queue[tail++] = nxt;
        }
    }

    return tail;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_region_from_seed(const int *matrix, int rows, int cols, int seed_row, int seed_col, int *visited_from, int *steps, int *queue)
{
    if (!matrix || !visited_from || !steps || !queue || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(visited_from + i, vneg1, vl);
        __riscv_vse32_v_i32m1(steps + i, vneg1, vl);
        i += (int)vl;
    }

    if (seed_row < 0 || seed_row >= rows || seed_col < 0 || seed_col >= cols) {
        return 0;
    }

    int seed = seed_row * cols + seed_col;
    if (matrix[seed] == 0) {
        return 0;
    }

    visited_from[seed] = seed;
    steps[seed] = 0;

    int head = 0;
    int tail = 0;
    queue[tail++] = seed;

    while (head < tail) {
        int cur = queue[head++];
        int r = cur / cols;
        int c = cur - r * cols;
        int next_step = steps[cur] + 1;

        int nxt_arr[4];
        unsigned int valid_arr[4];

        nxt_arr[0] = cur - cols;
        nxt_arr[1] = cur + cols;
        nxt_arr[2] = cur - 1;
        nxt_arr[3] = cur + 1;

        valid_arr[0] = (unsigned)(r > 0);
        valid_arr[1] = (unsigned)(r + 1 < rows);
        valid_arr[2] = (unsigned)(c > 0);
        valid_arr[3] = (unsigned)(c + 1 < cols);

        int d = 0;
        while (d < 4) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - d));

            vint32m1_t vnxt = __riscv_vle32_v_i32m1(nxt_arr + d, vl);
            vuint32m1_t vvalid = __riscv_vle32_v_u32m1(valid_arr + d, vl);
            vbool32_t m_valid = __riscv_vmsne_vx_u32m1_b32(vvalid, 0, vl);

            vuint32m1_t vnxt_u = __riscv_vreinterpret_v_i32m1_u32m1(vnxt);
            vuint32m1_t voff = __riscv_vsll_vx_u32m1(vnxt_u, 2, vl);

            vint32m1_t vmat = __riscv_vluxei32_v_i32m1_m(m_valid, matrix, voff, vl);
            vbool32_t m_nonzero = __riscv_vmsne_vx_i32m1_b32(vmat, 0, vl);

            vint32m1_t vfrom =
                __riscv_vluxei32_v_i32m1_m(m_valid, (const int32_t *)visited_from, voff, vl);
            vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vfrom, -1, vl);

            vbool32_t m_ok =
                __riscv_vmand_mm_b32(m_valid, __riscv_vmand_mm_b32(m_nonzero, m_unvis, vl), vl);

            if (__riscv_vfirst_m_b32(m_ok, vl) >= 0) {
                vint32m1_t vcur = __riscv_vmv_v_x_i32m1(cur, vl);
                vint32m1_t vstep = __riscv_vmv_v_x_i32m1(next_step, vl);

                __riscv_vsuxei32_v_i32m1_m(m_ok, (int32_t *)visited_from, voff, vcur, vl);
                __riscv_vsuxei32_v_i32m1_m(m_ok, (int32_t *)steps, voff, vstep, vl);

                size_t cnt = __riscv_vcpop_m_b32(m_ok, vl);
                vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vnxt, m_ok, vl);
                size_t vl_store = __riscv_vsetvl_e32m1(cnt);
                __riscv_vse32_v_i32m1(queue + tail, vpacked, vl_store);
                tail += (int)cnt;
            }

            d += (int)vl;
        }
    }

    return tail;
}
