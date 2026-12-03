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

(* Carriers given to calls: an example of what the fragment of
   FlambdaReaperUnboxingRefinesClosuresHeldUsesSpec.v leaves out.

   This file is to be reviewed: the example and its statement. The proof
   is in FlambdaReaperUnboxingRefinesClosuresHeldCallProofs.v, which needs
   no review.

   [HeldCallExample] is FieldsExample of
   FlambdaReaperUnboxingRefinesClosuresFieldsSpec.v with the load and the
   call moved into code of the unit: code 55 reads the closure [x13] off
   the field 0 of its parameter [x42] and calls it directly, and the
   handler 20 calls the closure [x65] of 55 with its parameter [x21],
   which holds the block [x11] or [x12] of the closure [x60]. With the
   least tables and the least closed table (empty), the rules unbox the
   block [x10] held in the slot 80 of the set of [x60], whose
   representation then changes ([HeldExample.r]): the blocks [x11] and
   [x12], the parameter [x21] and the parameter [x42] of 55 hold a closure
   of a set that changes, and so are carriers. The unit, its first
   rebuild and its rebuild in the mode of the fix exit with 47: nothing
   goes wrong. The unit is not of the fragment of round cf10 with those
   carriers: a call there gives no carrier ([no_held]), and code has no
   carrier among its parameters. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesClosuresFieldsSpec
  FlambdaReaperUnboxingRefinesClosuresHeldSpec
  FlambdaReaperUnboxingRefinesClosuresHeldUsesSpec.
From OxCamlFlambda2 Require FlambdaReaperLeast FlambdaReaperLeastSpec.
Import ListNotations.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Module HeldCallExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

(* Code 55 reads the closure [x13] off its parameter [x42] and calls
   it. *)
Definition code_55 : code :=
  Code [42] 43 5 6 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 13 Value (load 0 (Var 42))
       (Apply
          {| ap_callee := Var 13; ap_call_kind := Direct 54;
             ap_args := [int 32]; ap_continuation := 5;
             ap_exn_continuation := 6; ap_exn_extra_args := [];
             ap_args_arity := [Singleton Value];
             ap_return_arity := [Singleton Value] |})).

Definition unit_expr : expr :=
  Let_static [Bind_code 54 FieldsExample.code_54; Bind_code 55 code_55]
    (Let 10 Value (make_block [int 7; int 8])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [(80, Var 10)])
          (Let 65 Value (Closure_of_set 75 [(75, 55)] [])
             (Let_cont_non_recursive 20
                (Handler [21] (make_handler_metadata [Value])
                   (Apply
                      {| ap_callee := Var 65; ap_call_kind := Direct 55;
                         ap_args := [Var 21]; ap_continuation := 1;
                         ap_exn_continuation := 2; ap_exn_extra_args := [];
                         ap_args_arity := [Singleton Value];
                         ap_return_arity := [Singleton Value] |}))
                (Let 11 Value (make_block [Var 60])
                   (Let 12 Value (make_block [Var 60; int 0])
                      (Switch (Const (Naked_immediate 0))
                         [(0%Z, FieldsExample.to 20 [Var 11]);
                          (1%Z, FieldsExample.to 20 [Var 12])]))))))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match FlambdaReaperLeast.compute_least no_local facts 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

Definition cannot_change : list node := derive_cannot_change facts tables.

Definition dominated : list (node * node) := derive_dominated tables.

Definition to_unbox : list node :=
  derive_to_unbox no_local facts tables cannot_change max_unbox_size false.

Definition tcr : list node :=
  derive_to_change_representation no_local facts tables cannot_change
    max_unbox_size false to_unbox.

Definition code_deps : finite_map code_dep :=
  unit_code_deps Auto interface unit_expr.

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

Definition rebuilt : expr :=
  rebuild_unit_unbox_repr_fixed no_local facts tables cannot_change
    code_deps dominated to_unbox tcr true unit_expr.

(* The carriers: those of FieldsExample and the parameter [x42] of 55. *)
Definition held : finite_map shape :=
  [(11, [Some HeldExample.r]); (12, [Some HeldExample.r]);
   (21, [Some HeldExample.r]); (42, [Some HeldExample.r])].

End HeldCallExample.

(* ======================================================================== *)
(* The statement                                                            *)
(* ======================================================================== *)

(* The tables are the least, the least closed table is empty, the rules
   unbox [x10] and change the representation of the set of [x60]; the
   unit, its first rebuild and its rebuild exit with 47; the unit is not
   of the fragment of round cf10 with the carriers [held], nor with those
   of FieldsExample. *)
Definition held_call_example_statement : Prop :=
  let e := HeldCallExample.unit_expr in
  let F := HeldCallExample.facts in
  let T := HeldCallExample.tables in
  let exit47 :=
    Exits 1%positive [Value_const (Tagged_immediate 47%Z)] empty_heap in
  FlambdaReaperLeastSpec.least_solution Examples.no_local F T
  ∧ FlambdaReaperLeastSpec.least_solution Examples.no_local
      HeldCallExample.facts1 HeldCallExample.tables1
  ∧ HeldCallExample.cannot_change = []
  ∧ in_flow_fragment e = true
  ∧ HeldCallExample.to_unbox = [Node_variable 10%positive]
  ∧ mem_node (Node_variable 60%positive) HeldCallExample.tcr = true
  ∧ behaves (State e [] [] empty_static_env empty_heap no_reads) exit47
  ∧ behaves
      (State HeldCallExample.first [] [] empty_static_env empty_heap
         no_reads)
      exit47
  ∧ behaves
      (State HeldCallExample.rebuilt [] [] empty_static_env empty_heap
         no_reads)
      exit47
  ∧ repr_flow_held_d_nr (fun _ => false) (fun _ => false)
      HeldCallExample.held HeldExample.held_conts Examples.no_local F T
      HeldCallExample.cannot_change HeldCallExample.code_deps
      HeldCallExample.dominated HeldCallExample.to_unbox HeldCallExample.tcr
      HeldCallExample.facts1 HeldCallExample.tables1 e
    = false
  ∧ repr_flow_held_d_nr (fun _ => false) (fun _ => false)
      HeldExample.held HeldExample.held_conts Examples.no_local F T
      HeldCallExample.cannot_change HeldCallExample.code_deps
      HeldCallExample.dominated HeldCallExample.to_unbox HeldCallExample.tcr
      HeldCallExample.facts1 HeldCallExample.tables1 e
    = false.
