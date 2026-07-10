/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0251
 * Dataset record id: seed_270_codenet_snippet_bc4c3eb45057b84b
 * sample_id: seed_270_codenet_snippet_bc4c3eb45057b84b
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
int seed_fn_270_codenet_snip(const _Float16 *restrict dis0, int base_size, int levels, int *restrict final_dis) {
    if (base_size < 0) {
        base_size = 0;
    }
    if (base_size > 256) {
        base_size = 256;
    }
    if (levels < 1) {
        levels = 1;
    }
    if (levels > 10) {
        levels = 10;
    }

    int curr[256];
    int next[256];
    int curr_size = 0;
    for (int i = 0; i < base_size; i++) {
        float xf = (float)dis0[i];
        curr[curr_size++] = (int)xf;
    }
    if (curr_size == 0) {
        curr[0] = 1;
        curr_size = 1;
    }

    for (int i = 1; i < levels; i++) {
        int next_size = 0;
        for (int j = 0; j < 10; j++) {
            for (int k = 0; k < curr_size; k++) {
                int x = curr[k];
                if (x >= j) {
                    int nx = x;
                    if (nx == j) {
                        nx++;
                    }
                    if (next_size < 256) {
                        next[next_size++] = nx;
                    }
                }
            }
        }
        for (int t = 0; t < next_size; t++) {
            curr[t] = next[t];
        }
        curr_size = next_size;
        if (curr_size == 0) {
            break;
        }
    }

    if (final_dis) {
        for (int i = 0; i < curr_size; i++) {
            final_dis[i] = curr[i];
        }
    }
    return curr_size;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_fn_270_codenet_snip(const _Float16 *restrict dis0, int base_size, int levels, int *restrict final_dis)
{
    if (base_size < 0) base_size = 0;
    if (base_size > 256) base_size = 256;
    if (levels < 1) levels = 1;
    if (levels > 10) levels = 10;

    int curr[256];
    int next[256];
    int curr_size = 0;
    for (int i = 0; i < base_size; i++) {
        float xf = (float)dis0[i];
        curr[curr_size++] = (int)xf;
    }
    if (curr_size == 0) {
        curr[0] = 1;
        curr_size = 1;
    }

    for (int lvl = 1; lvl < levels; lvl++) {
        int next_size = 0;
        for (int j = 0; j < 10 && next_size < 256; j++) {
            int k = 0;
            while (k < curr_size && next_size < 256) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(curr_size - k));
                vint32m1_t vx = __riscv_vle32_v_i32m1(curr + k, vl);

                vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vx, j, vl);
                vbool32_t mge = __riscv_vmnot_m_b32(mlt, vl);
                size_t nsel = __riscv_vcpop_m_b32(mge, vl);
                if (nsel) {
                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vx, j, vl);
                    vint32m1_t vx_inc = __riscv_vadd_vx_i32m1(vx, 1, vl);
                    vint32m1_t vnx = __riscv_vmerge_vvm_i32m1(vx, vx_inc, meq, vl);

                    vint32m1_t packed = __riscv_vcompress_vm_i32m1(vnx, mge, vl);
                    size_t cap = (size_t)(256 - next_size);
                    size_t nstore = nsel;
                    if (nstore > cap) nstore = cap;
                    size_t vl_store = __riscv_vsetvl_e32m1(nstore);
                    __riscv_vse32_v_i32m1(next + next_size, packed, vl_store);
                    next_size += (int)nstore;
                }

                k += (int)vl;
            }
        }

        for (int t = 0; t < next_size;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(next_size - t));
            vint32m1_t v = __riscv_vle32_v_i32m1(next + t, vl);
            __riscv_vse32_v_i32m1(curr + t, v, vl);
            t += (int)vl;
        }
        curr_size = next_size;
        if (curr_size == 0) break;
    }

    if (final_dis) {
        for (int i = 0; i < curr_size;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(curr_size - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(curr + i, vl);
            __riscv_vse32_v_i32m1(final_dis + i, v, vl);
            i += (int)vl;
        }
    }
    return curr_size;
}
