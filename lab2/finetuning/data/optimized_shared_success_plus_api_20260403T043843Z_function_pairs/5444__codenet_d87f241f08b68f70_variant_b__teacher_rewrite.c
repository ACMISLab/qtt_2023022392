/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5444
 * Dataset record id: teacher::codenet_d87f241f08b68f70_variant_b::grounded_direct_v1
 * sample_id: codenet_d87f241f08b68f70_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_fp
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
void smooth_and_row_partition(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            float sum = 0.0f;
            int cnt = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr * src_stride + cc];
                            cnt++;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            dst[r * dst_stride + c] = sum / (float)cnt;
            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        float pivot = dst[r * dst_stride + (cols >> 1)];
        int i = 0;
        int j = cols - 1;
        while (i <= j) {
            while (i < cols && dst[r * dst_stride + i] < pivot) {
                i++;
            }
            while (j >= 0 && dst[r * dst_stride + j] > pivot) {
                j--;
            }
            if (i <= j) {
                float tmp = dst[r * dst_stride + i];
                dst[r * dst_stride + i] = dst[r * dst_stride + j];
                dst[r * dst_stride + j] = tmp;
                i++;
                j--;
            }
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_and_row_partition(const float *src, float *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    int r = 0;
    while (r < rows) {
        const float *row_prev = (r > 0) ? (src + (r - 1) * src_stride) : (const float *)0;
        const float *row_cur = src + r * src_stride;
        const float *row_next = (r + 1 < rows) ? (src + (r + 1) * src_stride) : (const float *)0;
        float *out = dst + r * dst_stride;

        {
            float sum = 0.0f;
            int cnt = 0;
            if (row_prev != 0) {
                sum += row_prev[0];
                cnt++;
                if (cols > 1) {
                    sum += row_prev[1];
                    cnt++;
                }
            }
            sum += row_cur[0];
            cnt++;
            if (cols > 1) {
                sum += row_cur[1];
                cnt++;
            }
            if (row_next != 0) {
                sum += row_next[0];
                cnt++;
                if (cols > 1) {
                    sum += row_next[1];
                    cnt++;
                }
            }
            out[0] = sum / (float)cnt;
        }

        if (cols > 2) {
            int c = 1;
            int interior_end = cols - 1;

            if (row_prev != 0 && row_next != 0) {
                const float inv = 1.0f / 9.0f;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vfloat32m1_t vsum = __riscv_vle32_v_f32m1(row_prev + c - 1, vl);
                    vfloat32m1_t vtmp = __riscv_vle32_v_f32m1(row_prev + c, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                    vtmp = __riscv_vle32_v_f32m1(row_prev + c + 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);

                    vtmp = __riscv_vle32_v_f32m1(row_cur + c - 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                    vtmp = __riscv_vle32_v_f32m1(row_cur + c, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                    vtmp = __riscv_vle32_v_f32m1(row_cur + c + 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);

                    vtmp = __riscv_vle32_v_f32m1(row_next + c - 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                    vtmp = __riscv_vle32_v_f32m1(row_next + c, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                    vtmp = __riscv_vle32_v_f32m1(row_next + c + 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);

                    vsum = __riscv_vfmul_vf_f32m1(vsum, inv, vl);
                    __riscv_vse32_v_f32m1(out + c, vsum, vl);

                    c += (int)vl;
                }
            } else if (row_prev != 0 || row_next != 0) {
                const float *row_other = (row_prev != 0) ? row_prev : row_next;
                const float inv = 1.0f / 6.0f;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vfloat32m1_t vsum = __riscv_vle32_v_f32m1(row_cur + c - 1, vl);
                    vfloat32m1_t vtmp = __riscv_vle32_v_f32m1(row_cur + c, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                    vtmp = __riscv_vle32_v_f32m1(row_cur + c + 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);

                    vtmp = __riscv_vle32_v_f32m1(row_other + c - 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                    vtmp = __riscv_vle32_v_f32m1(row_other + c, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                    vtmp = __riscv_vle32_v_f32m1(row_other + c + 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);

                    vsum = __riscv_vfmul_vf_f32m1(vsum, inv, vl);
                    __riscv_vse32_v_f32m1(out + c, vsum, vl);

                    c += (int)vl;
                }
            } else {
                const float inv = 1.0f / 3.0f;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vfloat32m1_t vsum = __riscv_vle32_v_f32m1(row_cur + c - 1, vl);
                    vfloat32m1_t vtmp = __riscv_vle32_v_f32m1(row_cur + c, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);
                    vtmp = __riscv_vle32_v_f32m1(row_cur + c + 1, vl);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vtmp, vl);

                    vsum = __riscv_vfmul_vf_f32m1(vsum, inv, vl);
                    __riscv_vse32_v_f32m1(out + c, vsum, vl);

                    c += (int)vl;
                }
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            float sum = 0.0f;
            int cnt = 0;
            if (row_prev != 0) {
                sum += row_prev[c - 1];
                sum += row_prev[c];
                cnt += 2;
            }
            sum += row_cur[c - 1];
            sum += row_cur[c];
            cnt += 2;
            if (row_next != 0) {
                sum += row_next[c - 1];
                sum += row_next[c];
                cnt += 2;
            }
            out[c] = sum / (float)cnt;
        }

        r++;
    }

    r = 0;
    while (r < rows) {
        float *row = dst + r * dst_stride;
        float pivot = row[cols >> 1];
        int i = 0;
        int j = cols - 1;

        while (i <= j) {
            while (i < cols && row[i] < pivot) {
                i++;
            }
            while (j >= 0 && row[j] > pivot) {
                j--;
            }
            if (i <= j) {
                float tmp = row[i];
                row[i] = row[j];
                row[j] = tmp;
                i++;
                j--;
            }
        }

        r++;
    }
}
