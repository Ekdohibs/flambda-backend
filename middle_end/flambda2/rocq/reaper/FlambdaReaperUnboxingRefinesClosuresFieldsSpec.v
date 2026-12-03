(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* A unit in which a closure of a set that changes its representation is
   held in fields of blocks, outside the fragments of the statements of
   the changes of representation
   (FlambdaReaperUnboxingRefinesClosuresUpSpec.v and those it widens),
   whose binding of a block asks its fields to be no changed name. The
   relation of the values of the two runs for such units is
   FlambdaReaperUnboxingRefinesClosuresFieldsProofs.vrel; no statement
   covers them yet.

   This file is to be reviewed: the example and its statement. The proof
   is in FlambdaReaperUnboxingRefinesClosuresFieldsProofs.v, which needs
   no review.

   [repr_fields_example_statement] ([FieldsExample]): the code 54 of
   FlambdaReaperUnboxingRefinesClosuresSpec.TwoFieldsExample reads its
   slot 80, which holds the block [x10] of 7 and 8, and adds its
   parameter; the unit stores the closure [x60] of 54 in the blocks [x11]
   and [x12], gives the one or the other to the handler 20 by a switch,
   and there loads the closure from the field 0 and calls it with 32.
   With the least tables, the rules unbox [x10], and the set of [x60]
   changes its representation; [x11] and [x12], which both reach the
   parameter of 20, are not unboxed. The unit is not of
   [repr_flow_up_nr] (with no code taken to never return and none in
   [up]). In the rebuild in the mode of the fix, [x11] and [x12] hold the
   closure of the new representation, of the new slots 81 and 82
   ([rebuilt]), and the code reads them; the unit, the first rebuild and
   the rebuild exit with 47, so that, by their runs, the rebuilt unit
   refines the first rebuild, and the unit up to observation. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing FlambdaUnusedStaticsSpec
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesClosuresUpSpec.
From OxCamlFlambda2 Require FlambdaReaperLeast.
Import ListNotations.

Module FieldsExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition add (a b : simple) : named :=
  Prim (Binary (Int_arith Standard_tagged_immediate Add)) [a; b].

Definition code_54 : code :=
  Code [40] 41 3 4 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 45 Value (Project_value_slot_from 70 80 (Var 41))
       (Let 46 Value (load 0 (Var 45))
          (Let 47 Value (load 1 (Var 45))
             (Let 48 Value (add (Var 46) (Var 47))
                (Let 49 Value (add (Var 48) (Var 40))
                   (return_to 3 [Var 49])))))).

Definition to (k : continuation) (args : list simple) : apply_cont :=
  {| ac_continuation := k; ac_args := args; ac_trap_action := None |}.

Definition call (a : arity) : apply_expr :=
  {| ap_callee := Var 13; ap_call_kind := Direct 54; ap_args := [int 32];
     ap_continuation := 1; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := a; ap_return_arity := a |}.

Definition unit_expr : expr :=
  Let_static [Bind_code 54 code_54]
    (Let 10 Value (make_block [int 7; int 8])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [(80, Var 10)])
          (Let_cont_non_recursive 20
             (Handler [21] (make_handler_metadata [Value])
                (Let 13 Value (load 0 (Var 21))
                   (Apply (call [Singleton Value]))))
             (Let 11 Value (make_block [Var 60])
                (Let 12 Value (make_block [Var 60; int 0])
                   (Switch (Const (Naked_immediate 0))
                      [(0%Z, to 20 [Var 11]); (1%Z, to 20 [Var 12])])))))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match FlambdaReaperLeast.compute_least no_local facts 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

Definition dominated : list (node * node) := derive_dominated tables.

Definition to_unbox : list node :=
  derive_to_unbox no_local facts tables [] max_unbox_size false.

Definition tcr : list node :=
  derive_to_change_representation no_local facts tables [] max_unbox_size
    false to_unbox.

Definition code_deps : finite_map code_dep :=
  unit_code_deps Auto interface unit_expr.

(* The first rebuilt unit, analysed again. *)
Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface unit_expr tables [] true).

Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

Definition arity1 : arity := [Unboxed_product [Singleton Value]].

Definition metadata1 : code_metadata :=
  {| cm_params_arity := arity1;
     cm_params_subkinds := [];
     cm_result_arity := arity1;
     cm_result_subkinds := [];
     cm_is_tupled := false;
     cm_is_stub := false |}.

(* The rebuild in the mode of the fix: [x10] is the variables 63 and 64,
   the new slots 81 and 82 of the set of [x60], which [x11] and [x12]
   hold; the code reads the slots into the variables 61 and 62 of the
   fields of [x45]; the field 1 of [x12], which nothing reads, is
   poison. *)
Definition rebuilt : expr :=
  Let_static
    [Bind_code 54
       (Code [40] 41 3 4 metadata1
          (Let 62 Value (Project_value_slot_from 83 82 (Var 41))
             (Let 61 Value (Project_value_slot_from 83 81 (Var 41))
                (Let 46 Value (Simple (Var 61))
                   (Let 47 Value (Simple (Var 62))
                      (Let 48 Value (add (Var 46) (Var 47))
                         (Let 49 Value (add (Var 48) (Var 40))
                            (return_to 3 [Var 49]))))))))]
    (Let 64 Value (Simple (int 8))
       (Let 63 Value (Simple (int 7))
          (Let 60 Value
             (Closure_of_set 83 [(83, 54)] [(81, Var 63); (82, Var 64)])
             (Let_cont_non_recursive 20
                (Handler [21] (make_handler_metadata [Value])
                   (Let 13 Value (load 0 (Var 21)) (Apply (call arity1))))
                (Let 11 Value (make_block [Var 60])
                   (Let 12 Value (make_block [Var 60; Const (Poison Value)])
                      (Switch (Const (Naked_immediate 0))
                         [(0%Z, to 20 [Var 11]); (1%Z, to 20 [Var 12])]))))))).

End FieldsExample.

(* ======================================================================== *)
(* The statement                                                            *)
(* ======================================================================== *)

Definition repr_fields_example_statement : Prop :=
  repr_flow_up_nr (fun _ => false) (fun _ => false) Examples.no_local
    FieldsExample.facts FieldsExample.tables [] FieldsExample.code_deps
    FieldsExample.dominated FieldsExample.to_unbox FieldsExample.tcr
    FieldsExample.facts1 FieldsExample.tables1 FieldsExample.unit_expr
  = false
  ∧ FieldsExample.to_unbox = [Node_variable 10%positive]
  ∧ mem_node (Node_variable 60%positive) FieldsExample.tcr = true
  ∧ rebuild_unit_unbox_repr_fixed Examples.no_local FieldsExample.facts
      FieldsExample.tables [] FieldsExample.code_deps FieldsExample.dominated
      FieldsExample.to_unbox FieldsExample.tcr true FieldsExample.unit_expr
    = FieldsExample.rebuilt
  ∧ behaves
      (State FieldsExample.unit_expr [] [] empty_static_env empty_heap
         no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 47%Z)] empty_heap)
  ∧ behaves
      (State
         (first_rebuild Auto Examples.interface FieldsExample.unit_expr
            FieldsExample.tables [] true)
         [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 47%Z)] empty_heap)
  ∧ behaves
      (State FieldsExample.rebuilt [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 47%Z)] empty_heap)
  ∧ program_refines
      (first_rebuild Auto Examples.interface FieldsExample.unit_expr
         FieldsExample.tables [] true)
      FieldsExample.rebuilt
  ∧ program_refines_observably FieldsExample.unit_expr FieldsExample.rebuilt.
