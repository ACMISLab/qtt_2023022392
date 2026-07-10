/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3315
 * Dataset record id: teacher::codenet_7ddf3f76b367658a_simple_seed::grounded_direct_v1
 * sample_id: codenet_7ddf3f76b367658a_simple_seed
 * split: train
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
void fall(int *restrict row, int *restrict len_io, int fh) {
    int len = *len_io;
    int write = 0;
    for (int read = 0; read < len; ++read) {
        int v = row[read];
        if (v != 0) {
            if (write < fh) {
                row[write] = v;
            }
            ++write;
        }
    }
    int fill_begin = write < fh ? write : fh;
    for (int i = fill_begin; i < fh; ++i) {
        row[i] = 0;
    }
    *len_io = fh;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall(int *restrict row, int *restrict len_io, int fh)
{
    int len = *len_io;
    int write = 0;

    if (len > 0) {
        int read = 0;
        while (read < len && write < fh) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - read));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + read), vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            size_t cnt = __riscv_vcpop_m_b32(m, vl);
            if (cnt != 0) {
                int store_idx = write;
                int remaining_store = fh - store_idx;
                if (remaining_store > 0) {
                    size_t store_n = cnt;
                    if (store_n > (size_t)remaining_store)
                        store_n = (size_t)remaining_store;
                    if (store_n != 0) {
                        vint32m1_t vp = __riscv_vcompress_vm_i32m1(v, m, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(row + store_idx), vp, store_n);
                    }
                }
                write += (int)cnt;
            }

            read += (int)vl;
        }
    }

    if (write < fh) {
        int i = write;
        while (i < fh) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(fh - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + i), vz, vl);
            i += (int)vl;
        }
    }

    *len_io = fh;
}
