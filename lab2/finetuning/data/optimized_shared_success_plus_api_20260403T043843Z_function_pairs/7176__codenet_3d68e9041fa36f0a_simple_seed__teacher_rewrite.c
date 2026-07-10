/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7176
 * Dataset record id: teacher::codenet_3d68e9041fa36f0a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3d68e9041fa36f0a_simple_seed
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
void fall(int *restrict tile, int tile_count, int fh) {
    for (int t = 0; t < tile_count; ++t) {
        int base = t * fh;
        int write = 0;
        for (int i = 0; i < fh; ++i) {
            int v = tile[base + i];
            if (v != 0) {
                tile[base + write] = v;
                ++write;
            }
        }
        for (int i = write; i < fh; ++i) {
            tile[base + i] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall(int *restrict tile, int tile_count, int fh)
{
    for (int t = 0; t < tile_count; ++t) {
        int *p = tile + (ptrdiff_t)t * fh;
        int write = 0;

        for (int i = 0; i < fh;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(fh - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t cnt = __riscv_vcpop_m_b32(nz, vl);
            if (cnt) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, nz, vl);
                size_t vlw = __riscv_vsetvl_e32m1(cnt);
                __riscv_vse32_v_i32m1((int32_t *)(p + write), packed, vlw);
                write += (int)cnt;
            }
            i += (int)vl;
        }

        int rem = fh - write;
        for (int j = 0; j < rem;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rem - j));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(p + write + j), z, vl);
            j += (int)vl;
        }
    }
}
