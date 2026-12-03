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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresParamsSpec.v.

   The relation of the two rebuilds is built in
   FlambdaReaperUnboxingRefinesClosuresProofs.v, by induction on a unit of
   the fragment ([rebuild_repr_params_modes_with_refines_cc]): the code of
   [up] has the shapes of the decisions of its parameters ([CSf]) and is
   rebuilt into code that takes the variables of the fields of the
   parameters that it unboxes ([up_code_rebuilt]); a direct call of such
   code gives it the variables of the fields of its arguments
   ([up_call_rebuilt]), at those shapes; every other call enters code with
   plain parameters ([up_free]). The fragment of
   FlambdaReaperUnboxingRefinesClosuresOverSpec.v is the fragment with no
   code of [up] ([repr_over_within_params_unit]). The statements up to
   observation compose the first with the refinements of the change of
   calling conventions, the flow of the first rebuilt unit as
   FlambdaReaperUnboxingRefinesClosuresOverProofs.first_flow_o has it. The
   example is the statements applied, its premises computed. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesClosuresOverSpec
  FlambdaReaperUnboxingRefinesClosuresSimProofs
  FlambdaReaperUnboxingRefinesClosuresParamsSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperUnboxingRefinesClosuresProofs
  FlambdaReaperUnboxingRefinesClosuresOverProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperFlowProofs
  FlambdaReaperTypes FlambdaReaperTypesSpec FlambdaReaperTypesProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module RCP.
  Import FlambdaReaperUnboxingRefinesClosuresProofs.
  Abbreviation repr_over_within_params_unit :=
    repr_over_within_params_unit (only parsing).
  Abbreviation rebuild_repr_params_modes_with_refines_cc :=
    rebuild_repr_params_modes_with_refines_cc (only parsing).
  Abbreviation no_local_slots := no_local_slots (only parsing).
End RCP.
Module ROP.
  Import FlambdaReaperUnboxingRefinesClosuresOverProofs.
  Abbreviation first_flow_o := first_flow_o (only parsing).
End ROP.
Module TP.
  Import FlambdaReaperTypesProofs.
  Abbreviation rebuild_cc_with_types_refines_observably_local :=
    rebuild_cc_with_types_refines_observably_local (only parsing).
End TP.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem repr_params_holds_over : repr_params_holds_over_statement.
Proof.
  intros nr is_local F T cannot_change code_deps dominated to_unbox tcr reach
    rem e.
  exact (RCP.repr_over_within_params_unit nr is_local F T cannot_change
           code_deps dominated to_unbox tcr reach rem e).
Qed.

Theorem rebuild_repr_params_refines_cc :
  rebuild_repr_params_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr pdc nr up
    Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (RCP.rebuild_repr_params_modes_with_refines_cc None flag is_local u e
           T cannot_change dominated to_unbox tcr pdc nr
           (flow_reach2
              (traverse_unit flag u
                 (first_rebuild flag u e T cannot_change pdc))
              T1)
           (rem_reach
              (traverse_unit flag u
                 (first_rebuild flag u e T cannot_change pdc))
              T1)
           up Hslots Hfrag Hclosed Hrepr Hcheck
           (ROP.first_flow_o flag is_local u _ T1 Hslots Hfrag1 Hclosed1
              Hlrs1)).
Qed.

Theorem rebuild_repr_params_local : rebuild_repr_params_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr pdc nr up
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_params_refines_cc flag is_local u e T T1
              cannot_change dominated to_unbox tcr pdc nr up Hslots Hfrag
              Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck)).
Qed.

Theorem rebuild_repr_params_observably :
  rebuild_repr_params_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr pdc nr up
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (rebuild_repr_params_local flag is_local u e T T1 cannot_change
           dominated to_unbox tcr pdc nr up Hslots Hfrag Hany Hrk Hwf Hone
           Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck).
Qed.

Theorem rebuild_repr_params_with_types_refines_cc :
  rebuild_repr_params_with_types_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr b nr up
    Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (RCP.rebuild_repr_params_modes_with_refines_cc
           (FlambdaReaperTypes.subkinds_of_context
              (FlambdaReaperTypes.plain_context is_local
                 (traverse_unit flag u e) T [])
              (unit_code_deps flag u e) e)
           flag is_local u e T cannot_change dominated to_unbox tcr b nr
           (flow_reach2
              (traverse_unit flag u
                 (FlambdaReaperTypesSpec.first_rebuild_with_types flag
                    is_local u e T cannot_change b))
              T1)
           (rem_reach
              (traverse_unit flag u
                 (FlambdaReaperTypesSpec.first_rebuild_with_types flag
                    is_local u e T cannot_change b))
              T1)
           up Hslots Hfrag Hclosed Hrepr Hcheck
           (ROP.first_flow_o flag is_local u _ T1 Hslots Hfrag1 Hclosed1
              Hlrs1)).
Qed.

Theorem rebuild_repr_params_with_types_local :
  rebuild_repr_params_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr b nr up
    Hleast Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc
    Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (refines_observably_refines _ _ _
           (TP.rebuild_cc_with_types_refines_observably_local
              flag is_local u e T [] cannot_change b Hleast Hslots Hfrag Hany
              Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuild_repr_params_with_types_refines_cc flag is_local u e T T1
              cannot_change dominated to_unbox tcr b nr up Hslots Hfrag Hclosed
              Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck)).
Qed.

Theorem rebuild_repr_params_with_types_observably :
  rebuild_repr_params_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox tcr b nr up
    Hleast Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc
    Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck.
  exact (rebuild_repr_params_with_types_local flag is_local u e T T1
           cannot_change dominated to_unbox tcr b nr up Hleast Hslots Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hrepr Hcheck).
Qed.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Import FlambdaReaperUnboxing.Examples ParamsExample.

(* The example is an instance of the statements: the computed premises,
   the first rebuild and the rebuild rewritten into their computed
   forms. *)
Theorem repr_params_example : repr_params_example_statement.
Proof.
  assert (Hfirst : first_rebuild Auto interface unit_expr tables [] true
                   = first_rebuilt)
    by (vm_compute; reflexivity).
  assert (Hrebuilt : rebuild_unit_unbox_repr_fixed no_local
                       (traverse_unit Auto interface unit_expr) tables []
                       (unit_code_deps Auto interface unit_expr) dominated
                       to_unbox tcr true unit_expr
                     = rebuilt)
    by (vm_compute; reflexivity).
  assert (Hrepr : repr_flow_params_nr (fun _ => false)
                    (fun id => Pos.eqb id 54) no_local
                    (traverse_unit Auto interface unit_expr) tables []
                    (unit_code_deps Auto interface unit_expr) dominated
                    to_unbox tcr
                    (traverse_unit Auto interface
                       (first_rebuild Auto interface unit_expr tables [] true))
                    tables1 unit_expr
                  = true).
  { rewrite Hfirst. vm_compute. reflexivity. }
  assert (Hcc : program_refines
                  (first_rebuild Auto interface unit_expr tables [] true)
                  (rebuild_unit_unbox_repr_fixed no_local
                     (traverse_unit Auto interface unit_expr) tables []
                     (unit_code_deps Auto interface unit_expr) dominated
                     to_unbox tcr true unit_expr)).
  { apply (rebuild_repr_params_refines_cc Auto no_local interface unit_expr
             tables tables1 [] dominated to_unbox tcr true (fun _ => false)
             (fun id => Pos.eqb id 54));
      [ exact RCP.no_local_slots | | | | | | exact Hrepr | ];
      vm_compute; reflexivity. }
  assert (Hobs : program_refines_observably unit_expr rebuilt).
  { rewrite <- Hrebuilt.
    apply (rebuild_repr_params_observably Auto no_local interface unit_expr
             tables tables1 [] dominated to_unbox tcr true (fun _ => false)
             (fun id => Pos.eqb id 54));
      try exact Hrepr; try (vm_compute; reflexivity).
    - exact RCP.no_local_slots.
    - left. intros f. reflexivity. }
  rewrite Hfirst, Hrebuilt in Hcc.
  split; [ intros nr reach rem; vm_compute; reflexivity | ].
  do 6 (split; [ vm_compute; reflexivity | ]).
  split; [ exact Hcc | exact Hobs ].
Qed.
