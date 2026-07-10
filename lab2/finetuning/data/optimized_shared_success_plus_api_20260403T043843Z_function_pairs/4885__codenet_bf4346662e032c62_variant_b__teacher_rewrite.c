/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4885
 * Dataset record id: teacher::codenet_bf4346662e032c62_variant_b::grounded_direct_v1
 * sample_id: codenet_bf4346662e032c62_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void mat_pow_mod_blocked(int n, unsigned int exponent, int modulus, const int input[n][n], int output[n][n]) {
  if (n <= 0) {
    return;
  }

  int i = 0;
  int j = 0;
  if (modulus <= 1) {
    while (i < n) {
      j = 0;
      while (j < n) {
        output[i][j] = 0;
        j++;
      }
      i++;
    }
    return;
  }

  int current[n][n];
  int buffer[n][n];

  i = 0;
  while (i < n) {
    j = 0;
    while (j < n) {
      int v = input[i][j] % modulus;
      if (v < 0) {
        v += modulus;
      }
      current[i][j] = v;
      output[i][j] = (i == j) ? 1 : 0;
      j++;
    }
    i++;
  }

  const int tile = 4;

  while (exponent > 0u) {
    if ((exponent & 1u) != 0u) {
      i = 0;
      while (i < n) {
        j = 0;
        while (j < n) {
          buffer[i][j] = 0;
          j++;
        }
        i++;
      }

      int ii = 0;
      while (ii < n) {
        int jj = 0;
        while (jj < n) {
          int kk = 0;
          while (kk < n) {
            int i_end = ii + tile;
            int j_end = jj + tile;
            int k_end = kk + tile;
            if (i_end > n) i_end = n;
            if (j_end > n) j_end = n;
            if (k_end > n) k_end = n;

            i = ii;
            while (i < i_end) {
              int k = kk;
              while (k < k_end) {
                int left = output[i][k];
                if (left != 0) {
                  j = jj;
                  while (j < j_end) {
                    long long acc = (long long)buffer[i][j] + (long long)left * (long long)current[k][j];
                    buffer[i][j] = (int)(acc % modulus);
                    j++;
                  }
                }
                k++;
              }
              i++;
            }

            kk += tile;
          }
          jj += tile;
        }
        ii += tile;
      }

      i = 0;
      while (i < n) {
        j = 0;
        while (j < n) {
          output[i][j] = buffer[i][j];
          j++;
        }
        i++;
      }
    }

    i = 0;
    while (i < n) {
      j = 0;
      while (j < n) {
        buffer[i][j] = 0;
        j++;
      }
      i++;
    }

    int ii = 0;
    while (ii < n) {
      int jj = 0;
      while (jj < n) {
        int kk = 0;
        while (kk < n) {
          int i_end = ii + tile;
          int j_end = jj + tile;
          int k_end = kk + tile;
          if (i_end > n) i_end = n;
          if (j_end > n) j_end = n;
          if (k_end > n) k_end = n;

          i = ii;
          while (i < i_end) {
            int k = kk;
            while (k < k_end) {
              int left = current[i][k];
              if (left != 0) {
                j = jj;
                while (j < j_end) {
                  long long acc = (long long)buffer[i][j] + (long long)left * (long long)current[k][j];
                  buffer[i][j] = (int)(acc % modulus);
                  j++;
                }
              }
              k++;
            }
            i++;
          }

          kk += tile;
        }
        jj += tile;
      }
      ii += tile;
    }

    i = 0;
    while (i < n) {
      j = 0;
      while (j < n) {
        current[i][j] = buffer[i][j];
        j++;
      }
      i++;
    }

    exponent >>= 1u;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mat_pow_mod_blocked(int n, unsigned int exponent, int modulus, const int input[n][n], int output[n][n]) {
  if (n <= 0) {
    return;
  }

  if (modulus <= 1) {
    int i = 0;
    while (i < n) {
      int j = 0;
      while (j < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)&output[i][j], z, vl);
        j += (int)vl;
      }
      i++;
    }
    return;
  }

  int current[n][n];
  int buffer[n][n];

  int i = 0;
  while (i < n) {
    int j = 0;
    while (j < n) {
      int v = input[i][j] % modulus;
      if (v < 0) {
        v += modulus;
      }
      current[i][j] = v;
      j++;
    }

    j = 0;
    while (j < n) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
      vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
      __riscv_vse32_v_i32m1((int32_t *)&output[i][j], z, vl);
      j += (int)vl;
    }
    output[i][i] = 1;
    i++;
  }

  const int tile = 4;

  while (exponent > 0u) {
    if ((exponent & 1u) != 0u) {
      i = 0;
      while (i < n) {
        int j = 0;
        while (j < n) {
          size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
          vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
          __riscv_vse32_v_i32m1((int32_t *)&buffer[i][j], z, vl);
          j += (int)vl;
        }
        i++;
      }

      int ii = 0;
      while (ii < n) {
        int jj = 0;
        while (jj < n) {
          int kk = 0;
          while (kk < n) {
            int i_end = ii + tile;
            int j_end = jj + tile;
            int k_end = kk + tile;
            if (i_end > n) i_end = n;
            if (j_end > n) j_end = n;
            if (k_end > n) k_end = n;

            i = ii;
            while (i < i_end) {
              int k = kk;
              while (k < k_end) {
                int left = output[i][k];
                if (left != 0) {
                  int j = jj;
                  while (j < j_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                    vint32m1_t vbuf = __riscv_vle32_v_i32m1((const int32_t *)&buffer[i][j], vl);
                    vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)&current[k][j], vl);

                    vint64m2_t vacc = __riscv_vwcvt_x_x_v_i64m2(vbuf, vl);
                    vacc = __riscv_vwmacc_vx_i64m2(vacc, left, vcur, vl);
                    vacc = __riscv_vrem_vx_i64m2(vacc, (int64_t)modulus, vl);
                    vint32m1_t vnew = __riscv_vnclip_wx_i32m1(vacc, 0, 0, vl);

                    __riscv_vse32_v_i32m1((int32_t *)&buffer[i][j], vnew, vl);
                    j += (int)vl;
                  }
                }
                k++;
              }
              i++;
            }

            kk += tile;
          }
          jj += tile;
        }
        ii += tile;
      }

      i = 0;
      while (i < n) {
        int j = 0;
        while (j < n) {
          size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
          vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)&buffer[i][j], vl);
          __riscv_vse32_v_i32m1((int32_t *)&output[i][j], vb, vl);
          j += (int)vl;
        }
        i++;
      }
    }

    i = 0;
    while (i < n) {
      int j = 0;
      while (j < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)&buffer[i][j], z, vl);
        j += (int)vl;
      }
      i++;
    }

    int ii = 0;
    while (ii < n) {
      int jj = 0;
      while (jj < n) {
        int kk = 0;
        while (kk < n) {
          int i_end = ii + tile;
          int j_end = jj + tile;
          int k_end = kk + tile;
          if (i_end > n) i_end = n;
          if (j_end > n) j_end = n;
          if (k_end > n) k_end = n;

          i = ii;
          while (i < i_end) {
            int k = kk;
            while (k < k_end) {
              int left = current[i][k];
              if (left != 0) {
                int j = jj;
                while (j < j_end) {
                  size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                  vint32m1_t vbuf = __riscv_vle32_v_i32m1((const int32_t *)&buffer[i][j], vl);
                  vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)&current[k][j], vl);

                  vint64m2_t vacc = __riscv_vwcvt_x_x_v_i64m2(vbuf, vl);
                  vacc = __riscv_vwmacc_vx_i64m2(vacc, left, vcur, vl);
                  vacc = __riscv_vrem_vx_i64m2(vacc, (int64_t)modulus, vl);
                  vint32m1_t vnew = __riscv_vnclip_wx_i32m1(vacc, 0, 0, vl);

                  __riscv_vse32_v_i32m1((int32_t *)&buffer[i][j], vnew, vl);
                  j += (int)vl;
                }
              }
              k++;
            }
            i++;
          }

          kk += tile;
        }
        jj += tile;
      }
      ii += tile;
    }

    i = 0;
    while (i < n) {
      int j = 0;
      while (j < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)&buffer[i][j], vl);
        __riscv_vse32_v_i32m1((int32_t *)&current[i][j], vb, vl);
        j += (int)vl;
      }
      i++;
    }

    exponent >>= 1u;
  }
}
