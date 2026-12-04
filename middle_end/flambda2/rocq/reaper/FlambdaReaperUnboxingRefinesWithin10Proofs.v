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

(* The proofs of FlambdaReaperUnboxingRefinesWithin10Spec.v. Nothing here
   needs review.

   [region_param]: the premises are computed. For a renaming [r] that
   [renaming_ok] allows, [x17], a variable of the unit, and the constants
   are their own images, so that the renamed facts of the first rebuilt
   unit alias [x17] to the constants, and [x17], with no use in the
   unit's tables, is in [read_unused]; its usage [(x17, x17)] is not one
   of the constants. As in FlambdaReaperUnboxingRefinesWithin9Proofs.v,
   the checks are taken apart by lemmas on facts and tables that are not
   computed.

   [plain_read_usages_dropped]: the relation of the two runs of
   FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.v with the condition
   on the arguments [fun n => s_has_usage S n = false] and [dropped_unused]
   asked of the calls of the unit: an argument given poison is one that
   the mask drops, whose node has no use ([rebuild_arguments_dropped]).
   Such an argument meets [poison_argument_ok] by
   [unused_argument_poison] of FlambdaReaperUnboxingRefinesWithin9Proofs.v,
   its call having a use ([unused_argument_call], from [reads_rest]:
   [sites_met_dropped]); a constant given to a call with any source gives
   the constants any usage, or is poison whose node would then have any
   usage ([argument_constant_dropped]). The rest is the proof of
   [plain_read_usages] of FlambdaReaperUnboxingRefinesWithin9Proofs.v
   ([field_constant_dropped], [read_of_rest_dropped] are its
   [field_constant] and [read_of_rest] over the new relation). The
   statements with the any usage of the constants follow, and the
   examples are computed.

   [plain_read_valued]: the relation of the two runs with no argument
   given poison (whose renaming takes made nodes to made nodes), and the
   facts of the first rebuilt unit that
   FlambdaReaperUnboxingRefinesWithin10ShapeProofs.v shows good
   ([rebuilt_good]). The check is [read_usages_ok] ([read_of_rest_dropped]);
   a node of [read_unused] with a usage is asked by one of five clauses
   ([asked_read_cases]), and each gives the usage to the constants
   ([asked_usages]): a fact of the unit that the renamed fact is aliases
   the node to the constants in the unit's tables, which then have its
   usages ([usages_of_alias]); a fact given poison is an alias of a
   parameter of a continuation with a use (a contradiction), any usage or
   the use of code with a use (likewise), or a node of the returns of a
   witness ([returns_unused_ok]), or a read of a field given poison by a
   [Let] (whose variable has a use) or by a parameter of tupled code,
   whose tuple the [Is_int] read keeps alive: the block read has its
   [Is_int] field to the constants in the unit (its field is used, by
   [sources_usages] where the tuple has the block as a source), and the
   read gives the constants any usage. A propagate is on code with a use,
   which has any usage; an alias on any source to the constants is on the
   constants, which have any source ([consts_source_unit]); an argument
   given poison meets the condition of the section ([HAP]): none where
   the first rebuild keeps the arguments, and, for
   [plain_read_valued_dropped], an argument with no use, which has no
   usages, while the parameter that it reaches would have its usages. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin2Proofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs
  FlambdaReaperUnboxingRefinesWithin7Proofs
  FlambdaReaperUnboxingRefinesWithin8Proofs
  FlambdaReaperUnboxingRefinesWithin9PoisonProofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin6PoisonProofs
  FlambdaReaperUnboxingRefinesWithin10ShapeProofs
  FlambdaReaperWrapperShapeProofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperWrapperSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W2P.
  Import FlambdaReaperUnboxingRefinesWithin2Proofs.
  Abbreviation renamed_variable := renamed_variable (only parsing).
End W2P.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation renamed_all_constants := renamed_all_constants (only parsing).
  Abbreviation in_unused := in_unused (only parsing).
  Abbreviation P_has_usage := P_has_usage (only parsing).
  Abbreviation P_any_source := P_any_source (only parsing).
  Abbreviation P_any_usage := P_any_usage (only parsing).
  Abbreviation inb_In := inb_In (only parsing).
  Abbreviation poison_argument_spec := poison_argument_spec (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
  Abbreviation poison_constructor_spec :=
    poison_constructor_spec (only parsing).
End W3P.
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W6PP.
  Import FlambdaReaperUnboxingRefinesWithin6PoisonProofs.
  Abbreviation prepare_fold_facts := prepare_fold_facts (only parsing).
End W6PP.
Module W6P.
  Import FlambdaReaperUnboxingRefinesWithin6Proofs.
  Abbreviation aliases_of_callees := aliases_of_callees (only parsing).
  Abbreviation facts_poison_of_within := facts_poison_of_within (only parsing).
End W6P.
Module W7P.
  Import FlambdaReaperUnboxingRefinesWithin7Proofs.
  Abbreviation plain_callees_used := plain_callees_used (only parsing).
End W7P.
Module W8P.
  Import FlambdaReaperUnboxingRefinesWithin8Proofs.
  Abbreviation in_rename_alias := in_rename_alias (only parsing).
End W8P.
Module W9PP.
  Import FlambdaReaperUnboxingRefinesWithin9PoisonProofs.
  Abbreviation in_read := in_read (only parsing).
  Abbreviation asked_alias := asked_alias (only parsing).
  Abbreviation of_P0 := of_P0 (only parsing).
  Abbreviation asked_aias := asked_aias (only parsing).
End W9PP.
Module W9P.
  Import FlambdaReaperUnboxingRefinesWithin9Proofs.
  Abbreviation usages_of_read := usages_of_read (only parsing).
  Abbreviation reads_rest := reads_rest (only parsing).
  Abbreviation unused_argument_poison := unused_argument_poison (only parsing).
  Abbreviation plain_unit_reads_rest := plain_unit_reads_rest (only parsing).
  Abbreviation read_flow3_refines_cc := read_flow3_refines_cc (only parsing).
  Abbreviation read_flow3_observably_local :=
    read_flow3_observably_local (only parsing).
  Abbreviation read_flow3_refines_observably :=
    read_flow3_refines_observably (only parsing).
  Abbreviation read_never_refines_cc := read_never_refines_cc (only parsing).
  Abbreviation read_never_observably_local :=
    read_never_observably_local (only parsing).
  Abbreviation read_never_refines_observably :=
    read_never_refines_observably (only parsing).
End W9P.
Module W10R.
  Import FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.
  Abbreviation plain_unit_facts_rebuilt :=
    plain_unit_facts_rebuilt (only parsing).
  Abbreviation args_kept_rebuilt := args_kept_rebuilt (only parsing).
End W10R.
Module W10Sh.
  Import FlambdaReaperUnboxingRefinesWithin10ShapeProofs.
  Abbreviation good := good (only parsing).
  Abbreviation rebuilt_good := rebuilt_good (only parsing).
  Abbreviation args_kept_callee := args_kept_callee (only parsing).
End W10Sh.
Module RPE.
  Import RegionParamExample.
  Abbreviation unit_expr := unit_expr (only parsing).
  Abbreviation facts1 := facts1 (only parsing).
  Abbreviation facts := facts (only parsing).
  Abbreviation tables := tables (only parsing).
End RPE.

(* ======================================================================== *)
(* A parameter of kind [Region] given poison                                *)
(* ======================================================================== *)

Local Abbreviation consts := Node_all_constants.
Local Abbreviation x17 := (Node_variable 17%positive).

(* The code ids of a computed unit are in its table [cannot_change]. *)
Ltac code_ids_tac :=
  intros id Hid; apply (proj1 (among_In _ _)) in Hid; vm_compute in Hid;
  repeat (destruct Hid as [<- | Hid]; [ vm_compute; reflexivity | ]);
  destruct Hid.

Ltac plain_example_tac fuel :=
  unfold plain_no_constants;
  split; [ vm_compute; reflexivity | ];
  split; [ code_ids_tac | ];
  split; [ vm_compute; reflexivity | ];
  split; [ vm_compute; reflexivity | ];
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound
                    (fun _ => false) _ fuel);
           vm_compute; reflexivity | ];
  vm_compute; reflexivity.

(* The renamed facts of the first rebuilt unit alias [x17] to the
   constants. *)
Lemma x17_alias (r : list (node * node)) :
  renaming_ok r RPE.unit_expr = true ->
  (x17, consts) ∈ f_alias (rename_facts r RPE.facts1).
Proof.
  intros Hr.
  assert (Hv : renamed r x17 = x17).
  { apply (W2P.renamed_variable r RPE.unit_expr 17%positive Hr).
    apply (proj1 (among_In _ _)). vm_compute. reflexivity. }
  assert (Ha : (x17, consts) ∈ f_alias RPE.facts1)
    by (apply (proj1 (mem_pair_In _ _ _)); vm_compute; reflexivity).
  apply (W8P.in_rename_alias r) in Ha.
  rewrite Hv, (W3P.renamed_all_constants r RPE.unit_expr Hr) in Ha.
  exact Ha.
Qed.

Lemma x17_read (r : list (node * node)) :
  renaming_ok r RPE.unit_expr = true ->
  x17 ∈ read_unused (fun _ => false) RPE.facts RPE.tables
          (rename_facts r RPE.facts1).
Proof.
  intros Hr. apply (proj2 (W9PP.in_read _ _ _ _ x17)). split.
  - apply (proj1 (mem_node_In _ _)). vm_compute. reflexivity.
  - exact (W9PP.asked_alias _ _ _ _ x17 consts (x17_alias r Hr) eq_refl).
Qed.

Lemma region_usages (r : list (node * node)) :
  renaming_ok r RPE.unit_expr = true ->
  read_usages_ok (fun _ => false) RPE.facts RPE.tables
    (rename_facts r RPE.facts1)
  = false.
Proof.
  intros Hr.
  destruct (read_usages_ok (fun _ => false) RPE.facts RPE.tables
              (rename_facts r RPE.facts1)) eqn:E; [ exfalso | reflexivity ].
  unfold read_usages_ok in E. apply orb_true_iff in E as [E | E].
  - revert E. vm_compute. discriminate.
  - rewrite forallb_forall in E.
    assert (Hin : (x17, x17) ∈ t_usages RPE.tables)
      by (apply (proj1 (mem_pair_In _ _ _)); vm_compute; reflexivity).
    specialize (E _ Hin). cbv beta iota in E.
    rewrite (proj2 (mem_node_In _ _) (x17_read r Hr)) in E.
    cbn [negb orb] in E. revert E. vm_compute. discriminate.
Qed.

Theorem region_param : region_param_statement.
Proof.
  split; [ plain_example_tac 40 | ].
  split.
  { intros r Hr. split; [ exact (region_usages r Hr) | ].
    destruct (analysis_within_read (fun _ => false) r RPE.facts1 RPE.facts
                RPE.tables) eqn:E; [ exfalso | reflexivity ].
    unfold analysis_within_read in E. apply andb_true_iff in E as [E _].
    pose proof (W9P.usages_of_read _ _ _ _ E) as H.
    rewrite (region_usages r Hr) in H. discriminate H. }
  split; [ plain_example_tac 40 | ].
  vm_compute. reflexivity.
Qed.

(* ======================================================================== *)
(* Arguments given poison                                                   *)
(* ======================================================================== *)

Lemma mask_arguments_nil (en : rebuild_env) (args : list simple) :
  mask_arguments en [] args = args.
Proof.
  induction args as [ | s args IH]; [ reflexivity | ].
  cbn [mask_arguments]. f_equal. exact IH.
Qed.

(* The arguments that the mask drops, names with no use, are given
   poison where their node has no use. *)
Lemma mask_arguments_dropped (sol : solution) (en : rebuild_env)
    (mask : list bool) (args : list simple) :
  forallb
    (fun '(keep, s) =>
       keep
       || match s with
          | Const _ => true
          | Var _ | Symbol _ => negb (s_has_usage sol (node_of_simple s))
          end)
    (combine mask args)
  = true ->
  Forall2 (arg_le (fun n => s_has_usage sol n = false))
    (mask_arguments en mask args) args.
Proof.
  revert mask. induction args as [ | s args IH]; intros mask H.
  - destruct mask; constructor.
  - destruct mask as [ | keep mask].
    + rewrite mask_arguments_nil. apply forall2_arg_le_refl.
    + cbn [combine forallb] in H. apply andb_true_iff in H as [Hk H].
      cbn [mask_arguments]. constructor; [ | exact (IH mask H) ].
      unfold arg_le. destruct keep; [ left; reflexivity | ].
      cbn [orb] in Hk.
      destruct s as [x | sym | c]; cbn [poison_argument].
      * right. split; [ apply negb_true_iff in Hk; exact Hk | ].
        eexists. reflexivity.
      * right. split; [ apply negb_true_iff in Hk; exact Hk | ].
        eexists. reflexivity.
      * left. reflexivity.
Qed.

(* The arguments of a call whose arguments dropped have no use. *)
Lemma rebuild_arguments_dropped (F : facts) (sol : solution)
    (en : rebuild_env) (ap : apply_expr) :
  dropped_unused F sol ap = true ->
  Forall2 (arg_le (fun n => s_has_usage sol n = false))
    (rebuild_arguments F sol en ap) (ap_args ap).
Proof.
  unfold dropped_unused, rebuild_arguments. intros H. revert H.
  destruct (ap_callee ap) as [x | sym | c]; intros H.
  - exact (mask_arguments_dropped sol en _ _ H).
  - exact (mask_arguments_dropped sol en _ _ H).
  - clear H. induction (ap_args ap) as [ | s args IH]; constructor;
      [ | exact IH ].
    unfold arg_le.
    destruct (rewrite_simple_le sol en s) as [E | [(c0 & E) Hu]];
      [ left; exact E | right; split; [ exact Hu | exists c0; exact E ] ].
Qed.

Lemma pois_argument_inv (sol : solution) (AP : node -> Prop) (x : node)
    (i : nat) (w : node) (g : fact) :
  pois sol AP (Fact_argument x i w) g ->
  x = consts ∧ ∃ s, g = Fact_argument s i w ∧ AP s.
Proof.
  intros H. inversion H; subst. split; [ reflexivity | ].
  eexists. split; [ reflexivity | assumption ].
Qed.

Lemma nodes_argument (F : facts) (f : node) (i : nat) (b : node) :
  (f, i, b) ∈ f_argument F -> f ∈ nodes_of_facts F.
Proof.
  intros H. unfold nodes_of_facts. rewrite !in_app_iff.
  right; right; right; right; left. apply in_flat_map. exists (f, i, b).
  split; [ exact H | left; reflexivity ].
Qed.

Section Dropped.

Variable T : tables.
Variables L1 L : list fact.
Variable r : list (node * node).

Local Abbreviation F := (facts_of_list L).
Local Abbreviation FF := (rename_facts r (facts_of_list L1)).
Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation AP := (fun n => s_has_usage S n = false).

Hypothesis HL : tables_ok F T.
Hypothesis Hok : ∀ g, g ∈ L1 -> fact_ok S AP (rename_fact r g) L.
Hypothesis Hreads : W9P.reads_rest (fun _ => false) F T = true.
Hypothesis Hfp : facts_poison_ok (fun _ => false) F T FF = true.

(* The call of an argument of the unit with no use has a use. *)
Lemma unused_argument_call (s : node) (i : nat) (w : node) :
  Fact_argument s i w ∈ L -> s_has_usage S s = false ->
  s_has_usage S w = true.
Proof.
  intros Hin Hs. apply (proj2 (fol_argument L s i w)) in Hin.
  pose proof Hreads as Hu. unfold W9P.reads_rest in Hu. cbv zeta in Hu.
  apply andb_true_iff in Hu as [Hu _]. apply andb_true_iff in Hu as [Har _].
  rewrite forallb_forall in Har. specialize (Har _ Hin).
  cbv beta iota in Har. apply andb_true_iff in Har as [Har _].
  assert (HU : s ∈ U).
  { apply (proj2 (W3P.in_unused F T s)). split; [ | exact Hs ].
    apply in_or_app. right. exact (nodes_argument F s i w Hin). }
  rewrite (proj2 (mem_node_In _ _) HU) in Har. cbn [negb orb] in Har.
  rewrite (W3P.P_has_usage F T w) in Har. exact Har.
Qed.

(* The arguments given poison meet [poison_argument_ok]
   ([unused_argument_poison_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v), and the fields given poison
   the conditions of [constructor_sites_met]. *)
Lemma sites_met_dropped :
  poison_sites_met (fun _ => false) F T FF = true.
Proof.
  unfold poison_sites_met. apply andb_true_iff. split.
  - exact (constructor_sites_from_g T L1 L r AP HL Hok).
  - apply forallb_forall. intros [[x i] y] Hin.
    cbn [rename_facts f_argument] in Hin.
    apply in_map_iff in Hin as ([[f0 i'] w] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_argument in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply inb_true, fol_argument. exact H.
    + apply orb_true_iff. right.
      destruct (pois_argument_inv _ _ _ _ _ _ Hp) as (Ef & s & -> & HA).
      rewrite Ef.
      exact (W9P.unused_argument_poison (fun _ => false) F T s i'
               (renamed r w) (proj1 HL) (proj2 (fol_argument L _ _ _) Hg) HA
               (unused_argument_call s i' (renamed r w) Hg HA)).
Qed.

Lemma field_constant_dropped (b : node) (relation : field) :
  (b, relation, consts) ∈ f_constructor FF ->
  s_any_usage S b = true -> s_any_usage S consts = true.
Proof.
  intros Hin Hb.
  pose proof (check_closed_sound _ _ T (proj1 HL)) as HS.
  cbn [rename_facts f_constructor] in Hin.
  apply in_map_iff in Hin as ([[b0 rel'] f0] & Heq & Hin).
  injection Heq as Eb Erel Ef. subst b relation.
  apply fol_constructor in Hin.
  destruct (Hok _ Hin) as [H | (g & Hg & Hp)].
  - cbn [rename_fact map_fact] in H. rewrite Ef in H.
    apply fol_constructor in H.
    exact (any_usage_constructor _ _ _ HS _ rel' consts Hb H eq_refl).
  - cbn [rename_fact map_fact] in Hp. rewrite Ef in Hp.
    inversion Hp as [ | | b' fl s Hs Hsrc Hreal | | ]. subst.
    apply fol_constructor in Hg. exfalso. destruct Hs as [Hs | Hs].
    + pose proof (any_usage_constructor _ _ _ HS _ rel' s Hb Hg eq_refl)
        as Ha.
      rewrite (has_usage_any _ _ _ HS s Ha) in Hs. discriminate Hs.
    + rewrite (field_used_any_usage _ _ _ HS _ rel' s Hg Hb eq_refl) in Hs.
      discriminate Hs.
Qed.

(* A constant given as an argument by [FF] to a call with any source gives
   the constants any usage: no argument is given poison, and the call of
   an argument of the unit has a use. *)

(* A constant given as an argument by [FF] to a call with any source gives
   the constants any usage: an argument of the unit, whose call has a use,
   or an argument given poison, whose node has no use, while any source of
   the call would give it any usage. *)
Lemma argument_constant_dropped (i : nat) (w : node) :
  (consts, i, w) ∈ f_argument FF ->
  s_any_source P w = true -> s_any_usage S consts = true.
Proof.
  intros Hin Hw.
  pose proof (check_closed_sound _ _ T (proj1 HL)) as HS.
  cbn [rename_facts f_argument] in Hin.
  apply in_map_iff in Hin as ([[f0 i'] w0] & Heq & Hin).
  injection Heq as Ef Ei Ew. subst i w.
  apply fol_argument in Hin.
  pose proof Hreads as Hu. unfold W9P.reads_rest in Hu. cbv zeta in Hu.
  apply andb_true_iff in Hu as [Hu _].
  apply andb_true_iff in Hu as [Har0 _].
  rewrite forallb_forall in Har0.
  destruct (Hok _ Hin) as [H | (g & Hg & Hp)].
  - cbn [rename_fact map_fact] in H. rewrite Ef in H.
    apply fol_argument in H.
    apply (W3P.P_any_source F T) in Hw as [Hw | Hw].
    + exact (any_usage_argument _ _ _ HS _ i' consts Hw H).
    + specialize (Har0 _ H).
      cbv beta iota in Har0. apply andb_true_iff in Har0 as [_ Har0].
      rewrite (proj2 (mem_node_In _ _) Hw) in Har0. exact Har0.
  - exfalso. cbn [rename_fact map_fact] in Hp.
    destruct (pois_argument_inv _ _ _ _ _ _ Hp) as (_ & s & -> & HA).
    apply fol_argument in Hg.
    apply (W3P.P_any_source F T) in Hw as [Hw | Hw].
    + pose proof (any_usage_argument _ _ _ HS _ i' s Hw Hg) as Ha.
      rewrite (has_usage_any _ _ _ HS s Ha) in HA. discriminate HA.
    + specialize (Har0 _ Hg).
      cbv beta iota in Har0. apply andb_true_iff in Har0 as [_ Har0].
      rewrite (proj2 (mem_node_In _ _) Hw) in Har0. cbn [negb orb] in Har0.
      rewrite (W3P.P_any_usage F T s) in Har0.
      rewrite (has_usage_any _ _ _ HS s Har0) in HA. discriminate HA.
Qed.

Lemma read_of_rest_dropped_g :
  forallb
    (fun '(c, t, f) => negb (mem_node c U) || s_alias P t f)
    (f_alias_if_any_source FF)
  = true ->
  read_poison_ok (fun _ => false) F T FF
  = read_usages_ok (fun _ => false) F T FF.
Proof.
  intros Hal.
  destruct (read_usages_ok (fun _ => false) F T FF) eqn:Eu.
  2: { destruct (read_poison_ok (fun _ => false) F T FF) eqn:Ep;
         [ | reflexivity ].
       rewrite (W9P.usages_of_read _ _ _ _ Ep) in Eu. discriminate Eu. }
  pose proof Hfp as Hf. unfold facts_poison_ok in Hf.
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf Har].
  apply andb_true_iff in Hf as [Hf Hc]. apply andb_true_iff in Hf as [_ Hac].
  rewrite forallb_forall in Har, Hc.
  pose proof Hreads as Hu. unfold W9P.reads_rest in Hu. cbv zeta in Hu.
  apply andb_true_iff in Hu as [Hu Hac0].
  apply andb_true_iff in Hu as [Har0 Hc0].
  rewrite forallb_forall in Har0, Hc0, Hac0.
  unfold read_poison_ok.
  repeat (apply andb_true_iff; split).
  - unfold read_constants_ok.
    destruct (s_any_usage P consts) eqn:Ec; [ reflexivity | ].
    cbn [orb]. unfold read_usages_ok in Eu. cbv zeta in Eu.
    rewrite Ec in Eu. cbn [orb] in Eu. rewrite Eu. cbn [andb].
    apply andb_true_iff. split.
    + apply forallb_forall. intros [[b rel] f] Hin. cbv beta iota.
      destruct (node_eqb f consts) eqn:Ef; [ | reflexivity ].
      apply node_eqb_eq in Ef. subst f. cbn [negb orb].
      destruct (s_any_usage P b) eqn:Eb; [ | reflexivity ].
      exfalso. rewrite (W3P.P_any_usage F T consts),
                 (field_constant_dropped b rel Hin Eb) in Ec.
      discriminate Ec.
    + apply forallb_forall. intros [[f i] w] Hin. cbv beta iota.
      destruct (node_eqb f consts) eqn:Ef; [ | reflexivity ].
      apply node_eqb_eq in Ef. subst f. cbn [negb orb].
      destruct (s_any_source P w) eqn:Ew; [ | reflexivity ].
      exfalso. rewrite (W3P.P_any_usage F T consts),
                 (argument_constant_dropped i w Hin Ew) in Ec.
      discriminate Ec.
  - rewrite forallb_forall in Hal |- *. intros [[c t] f] Hin.
    specialize (Hal _ Hin). cbv beta iota in Hal |- *.
    destruct (mem_node c (unused_nodes F T)); [ | reflexivity ].
    cbn [negb orb] in Hal |- *.
    exact (W9PP.of_P0 (fun _ => false) F T FF t f
             (W9PP.asked_aias (fun _ => false) F T FF c t f Hin) Hal).
  - apply forallb_forall. intros [[f i] w] Hin.
    specialize (Har _ Hin). cbv beta iota in Har.
    destruct (inb node_nat_node_eq_dec (f, i, w) (f_argument F)) eqn:Ein.
    + exact (Har0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Har.
      destruct (W3P.poison_argument_spec F T _ _ _ Har) as (-> & _ & Hw & _).
      rewrite Hw, orb_true_r. cbn [andb].
      destruct (mem_node w (unused_nodes F T)) eqn:Ew; [ | reflexivity ].
      exfalso. apply mem_node_In in Ew.
      rewrite (W3P.P_has_usage F T w), (W3P.unused_has_usage F T w Ew) in Hw.
      discriminate Hw.
  - apply forallb_forall. intros [[b relation] f] Hin.
    specialize (Hc _ Hin). cbv beta iota in Hc.
    destruct (inb node_field_node_eq_dec (b, relation, f) (f_constructor F))
      eqn:Ein.
    + exact (Hc0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Hc.
      destruct (W3P.poison_constructor_spec (fun _ => false) F T _ _ _ Hc)
        as (_ & _ & _ & Hs & _).
      rewrite Hs, orb_true_r. reflexivity.
  - apply forallb_forall. intros [[t relation] b] Hin.
    exact (Hac0 _ (FlambdaReaperUnboxingRefinesWithinProofs.list_within_In _ _ _
                    Hac _ Hin)).
Qed.

End Dropped.

Section DroppedLeast.

Variable T : tables.
Variables L1 L : list fact.
Variable r : list (node * node).

Local Abbreviation F := (facts_of_list L).
Local Abbreviation FF := (rename_facts r (facts_of_list L1)).
Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation AP := (fun n => s_has_usage S n = false).

Hypothesis HL : least_solution (fun _ => false) F T.
Hypothesis Hok : ∀ g, g ∈ L1 -> fact_ok S AP (rename_fact r g) L.
Hypothesis Hreads : W9P.reads_rest (fun _ => false) F T = true.
Hypothesis Hfp : facts_poison_ok (fun _ => false) F T FF = true.

Lemma read_of_rest_dropped :
  forallb
    (fun '(c, t, f) => negb (mem_node c U) || s_alias P t f)
    (f_alias_if_any_source FF)
  = true ->
  read_poison_ok (fun _ => false) F T FF
  = read_usages_ok (fun _ => false) F T FF.
Proof.
  exact (read_of_rest_dropped_g T L1 L r (least_tables_ok _ _ HL) Hok Hreads
           Hfp).
Qed.

End DroppedLeast.

(* [plain_read_usages_dropped_statement] for tables that pass
   [tables_ok], [reads_rest] and [callees_used], as least tables and those
   of the compiler's schedule do. *)
Lemma plain_read_usages_dropped_g
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok
    (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
  = true ->
  tables_ok (traverse_unit flag u e) T ->
  W9P.reads_rest (fun _ => false) (traverse_unit flag u e) T = true ->
  callees_used T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
  = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = read_usages_ok (fun _ => false) (traverse_unit flag u e) T
          (rename_facts r
             (traverse_unit flag u
                (first_rebuild flag u e T cannot_change pdc))).
Proof.
  intros Hpu Hcc Hpr Hdr HL Hreads Hcal.
  destruct (W10R.plain_unit_facts_rebuilt flag (fun _ => false) u e T
              cannot_change pdc
              (fun n => s_has_usage (solution_of_tables T) n = false)
              (fun _ => true)
              (dropped_unused (traverse_unit flag u e) (solution_of_tables T))
              (fun en ap Hd _ _ => rebuild_arguments_dropped _ _ en ap Hd)
              (unit_calls_ok_true _) Hdr Hpu Hcc Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hv & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (W6P.aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  rewrite HF1 in Hal |- *. rewrite HF in HL, Hreads, Hal |- *.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply W6P.facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r _ eq_refl
               (check_closed_sound _ _ T (proj1 HL)) Hok).
    - exact (sites_met_dropped T L1 L r HL Hok Hreads). }
  unfold analysis_within_read. rewrite Hfp, andb_true_r.
  exact (read_of_rest_dropped_g T L1 L r HL Hok Hreads Hfp Hal).
Qed.

Theorem plain_read_usages_dropped : plain_read_usages_dropped_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hdr HL.
  exact (plain_read_usages_dropped_g flag u e T cannot_change pdc Hpu Hcc Hpr
           Hdr (least_tables_ok _ _ HL)
           (W9P.plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
           (W7P.plain_callees_used flag u e T cannot_change pdc Hpu Hcc Hpr
              HL)).
Qed.

Lemma plain_analysis_within_read_dropped_g
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok
    (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
  = true ->
  tables_ok (traverse_unit flag u e) T ->
  W9P.reads_rest (fun _ => false) (traverse_unit flag u e) T = true ->
  callees_used T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
  = true ->
  s_any_usage (solution_of_tables T) Node_all_constants = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hdr HL Hreads Hcal Hcu.
  destruct (plain_read_usages_dropped_g flag u e T cannot_change pdc Hpu Hcc
              Hpr Hdr HL Hreads Hcal)
    as (r & Hok & E).
  exists r. split; [ exact Hok | ]. rewrite E. unfold read_usages_ok.
  rewrite (W3P.P_any_usage _ T Node_all_constants), Hcu. reflexivity.
Qed.

Theorem plain_analysis_within_read_dropped :
  plain_analysis_within_read_dropped_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hdr HL Hcu.
  exact (plain_analysis_within_read_dropped_g flag u e T cannot_change pdc Hpu
           Hcc Hpr Hdr (least_tables_ok _ _ HL)
           (W9P.plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
           (W7P.plain_callees_used flag u e T cannot_change pdc Hpu Hcc Hpr
              HL)
           Hcu).
Qed.

Ltac finish_w10 :=
  first
    [ assumption
    | exact W5P.no_local_slots
    | left; intros; reflexivity
    | match goal with
      | H : least_solution _ _ _ |- check_closed _ _ _ = true =>
        exact (proj1 H)
      end ].

Theorem plain_dropped_flow3_refines_cc :
  plain_dropped_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_read_dropped flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w10.
Qed.

Theorem plain_dropped_flow3_observably_local :
  plain_dropped_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_read_dropped flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w10.
Qed.

Theorem plain_dropped_flow3_refines_observably :
  plain_dropped_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_read_dropped flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w10.
Qed.

Theorem plain_dropped_never_refines_cc :
  plain_dropped_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_read_dropped flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w10.
Qed.

Theorem plain_dropped_never_observably_local :
  plain_dropped_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_read_dropped flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w10.
Qed.

Theorem plain_dropped_never_refines_observably :
  plain_dropped_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_read_dropped flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w10.
Qed.

Theorem dropped_example : dropped_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ code_ids_tac | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    DroppedArgExample.facts 80); vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

Theorem used_argument_example : used_argument_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ code_ids_tac | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    UsedArgExample.facts 80); vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

Theorem dropped_read_example : dropped_read_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ code_ids_tac | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    DroppedReadExample.facts 80); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

(* ======================================================================== *)
(* A call made direct with the flag Auto                                    *)
(* ======================================================================== *)

Theorem auto_direct_example : auto_direct_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    AutoDirectExample.facts 80); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

(* ======================================================================== *)
(* The class with parameters of kinds of values                             *)
(* ======================================================================== *)

Lemma renamed_to_consts (r : list (node * node)) (n : node) :
  vals_made r -> renamed r n = consts -> n = consts.
Proof.
  intros Hv. unfold renamed. destruct (find _ r) as [[a m] | ] eqn:E;
    [ | auto ].
  apply find_some in E as [Hin _]. destruct (Hv _ Hin) as (k & Ek).
  cbn [snd] in Ek. subst m. discriminate.
Qed.

(* The cases of [asked_read], with no local field. *)
Lemma asked_read_cases (F : facts) (T : tables) (FF : facts) (n : node) :
  asked_read (fun _ => false) F T FF n = true ->
  (n, consts) ∈ f_alias FF
  ∨ (∃ i, (i, n, consts) ∈ f_propagate FF)
  ∨ (∃ c, (c, n, consts) ∈ f_alias_if_any_source FF)
  ∨ (∃ relation base b,
       (n, relation, base) ∈ f_accessor FF
       ∧ (b, relation, consts) ∈ f_constructor FF
       ∧ ((s_usages (solution_of_tables T) b base = true
           ∧ s_any_usage (solution_of_tables T) b = false)
          ∨ (s_sources (solution_of_tables T) base b = true
             ∧ s_any_source (solution_of_tables (poisoned_tables F T)) base
               = false)))
  ∨ (∃ b i w,
       (b, i, n) ∈ f_parameter FF ∧ (consts, i, w) ∈ f_argument FF
       ∧ ((s_usages (solution_of_tables T) b w = true
           ∧ s_any_usage (solution_of_tables T) b = false)
          ∨ (s_sources (solution_of_tables T) w b = true
             ∧ s_any_source (solution_of_tables (poisoned_tables F T)) w
               = false))).
Proof.
  unfold asked_read. intros H.
  repeat rewrite orb_true_iff in H.
  destruct H as [[[[H | H] | H] | H] | H].
  - left. apply existsb_exists in H as ([a b] & Hin & H).
    apply andb_true_iff in H as [Ha Hb].
    apply node_eqb_eq in Ha. apply node_eqb_eq in Hb. subst. exact Hin.
  - right; left. apply existsb_exists in H as ([[i t] f] & Hin & H).
    apply andb_true_iff in H as [Ht Hf].
    apply node_eqb_eq in Ht. apply node_eqb_eq in Hf. subst.
    exists i. exact Hin.
  - right; right; left. apply existsb_exists in H as ([[c t] f] & Hin & H).
    apply andb_true_iff in H as [Ht Hf].
    apply node_eqb_eq in Ht. apply node_eqb_eq in Hf. subst.
    exists c. exact Hin.
  - right; right; right; left.
    apply existsb_exists in H as ([[t relation] base] & Hin & H).
    apply andb_true_iff in H as [Ht H]. apply node_eqb_eq in Ht. subst t.
    apply existsb_exists in H as ([[b relation'] f] & Hin' & H).
    apply andb_true_iff in H as [H Hp]. apply andb_true_iff in H as [Hr Hf].
    apply field_eqb_eq in Hr. apply node_eqb_eq in Hf. subst.
    exists relation, base, b. split; [ exact Hin | split; [ exact Hin' | ] ].
    repeat rewrite orb_true_iff in Hp.
    destruct Hp as [[Hp | Hp] | Hp]; [ left | right | discriminate Hp ];
      apply andb_true_iff in Hp as [H1 H2]; apply negb_true_iff in H2;
      split; assumption.
  - right; right; right; right.
    apply existsb_exists in H as ([[b i] t] & Hin & H).
    apply andb_true_iff in H as [Ht H]. apply node_eqb_eq in Ht. subst t.
    apply existsb_exists in H as ([[f i'] w] & Hin' & H).
    apply andb_true_iff in H as [H Hp]. apply andb_true_iff in H as [Hf Hi].
    apply node_eqb_eq in Hf. apply Nat.eqb_eq in Hi. subst.
    exists b, i, w. split; [ exact Hin | split; [ exact Hin' | ] ].
    repeat rewrite orb_true_iff in Hp.
    destruct Hp as [Hp | Hp]; [ left | right ];
      apply andb_true_iff in Hp as [H1 H2]; apply negb_true_iff in H2;
      split; assumption.
Qed.

Section Sources.

Variable F : facts.
Variable T : tables.

Local Abbreviation S := (solution_of_tables T).

Hypothesis HL : least_solution (fun _ => false) F T.

(* In a least solution, a node of which [y] is a source passes its any
   usage to [y], and its usages, but where [y] has any usage. *)
Lemma sources_usages (x y : node) :
  s_sources S x y = true ->
  (s_any_usage S x = true -> s_any_usage S y = true)
  ∧ (∀ u, s_usages S x u = true ->
       s_any_usage S y = true ∨ s_usages S y u = true).
Proof.
  intros H.
  pose proof (check_closed_sound _ _ T (proj1 HL)) as HS.
  assert (Gen : ∀ at0,
            derivable (fun _ => false) (graph_of_facts F) S at0 ->
            match at0 with
            | Atom_sources x0 y0 =>
              (s_any_usage S x0 = true -> s_any_usage S y0 = true)
              ∧ (∀ u, s_usages S x0 u = true ->
                   s_any_usage S y0 = true ∨ s_usages S y0 u = true)
            | _ => True
            end).
  { apply derivable_ind; try (intros; exact I).
    - intros from relation base _ _. split; [ auto | ].
      intros u Hu. right. exact Hu.
    - intros to_ relation base _ _. split; [ auto | ].
      intros u Hu. right. exact Hu.
    - intros from to_ source _ [IA IU] _ Dal _ _.
      pose proof (FlambdaReaperLeastProofs.derivable_holds _ _ _ _ HS Dal)
        as Hal.
      cbn [holds] in Hal.
      split.
      + intros Ha. apply IA. exact (any_usage_alias _ _ _ HS to_ from Ha Hal).
      + intros u Hu. destruct (s_any_usage S from) eqn:Ef.
        * left. exact (IA eq_refl).
        * assert (Et : s_any_usage S to_ = false).
          { destruct (s_any_usage S to_) eqn:Et; [ | reflexivity ].
            rewrite (any_usage_alias _ _ _ HS to_ from Et Hal) in Ef.
            discriminate Ef. }
          exact (IU u (usages_alias _ _ _ HS to_ from u Hu Et Hal Ef)). }
  exact (Gen _ (proj2 HL (Atom_sources x y) H)).
Qed.

End Sources.

(* The traversal of a unit of the class gives the constants any source. *)
Lemma consts_source_unit (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) :
  plain_unit e = true ->
  Node_all_constants ∈ f_any_source (traverse_unit flag u e).
Proof.
  intros Hpu. rewrite (traverse_unit_eq flag u e). apply fol_any_source.
  apply (grows_facts _ _ (grows_unit_end _ _)).
  assert (H0 : Fact_any_source Node_all_constants ∈ acc_facts start_acc)
    by (cbn; right; left; reflexivity).
  destruct (plain_unit_cases e Hpu)
    as [(bs & body & -> & Hpb & _ & Hb) | Hplain].
  - set (env := unit_env flag u (Let_static bs body)). cbn [traverse].
    rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)).
    apply (grows_facts _ _ (proj1 grows_traverse body Hb _ _)).
    assert (G2 : ∀ a0, grows a0
                   (List.fold_left (fun a b => traverse_binding env b a) bs
                      a0)).
    { intros a0. apply grows_fold. intros a' b' Hb'.
      rewrite forallb_forall in Hpb. specialize (Hpb b' Hb').
      destruct b' as [id' c' | id' | s' k']; cbn in Hpb |- *;
        try apply grows_refl; try discriminate Hpb.
      exact (grows_traverse_code env id' c' a' Hpb). }
    apply (grows_facts _ _ (G2 _)). apply W6PP.prepare_fold_facts. exact H0.
  - apply (grows_facts _ _ (proj1 grows_traverse e Hplain _ _)). exact H0.
Qed.

(* The node given poison in place of the constants. *)
Ltac pois_tac :=
  first
    [ assumption
    | match goal with
      | E : Node_all_constants = _ |- _ => rewrite E; assumption
      | E : _ = Node_all_constants |- _ => rewrite <- E; assumption
      end ].

Section Valued.

Variable T : tables.
Variables L1 L1' L : list fact.
Variable r : list (node * node).

Local Abbreviation F := (facts_of_list L).
Local Abbreviation FF0 := (facts_of_list L1).
Local Abbreviation FF := (rename_facts r (facts_of_list L1)).
Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation ok := (fun id => s_has_usage S (Node_code_id id) = true).

(* Where an argument may be given poison. *)
Variable AP : node -> Prop.

Hypothesis HL : tables_ok F T.
Hypothesis Hok : ∀ g, g ∈ L1 -> fact_ok S AP (rename_fact r g) L.
Hypothesis Hk : keys_made r.
Hypothesis Hv : vals_made r.
Hypothesis HE : facts_of_list L1' = facts_of_list L1.
Hypothesis Hg : ∀ g, g ∈ L1' -> W10Sh.good L1' ok S g.
Hypothesis Hret : returns_unused_ok F T = true.
Hypothesis Hcu : check_used_code_ids T = true.
Hypothesis Hc0 : s_any_usage S consts = false.
Hypothesis Hcs : s_any_source S consts = true.
(* An argument that may be given poison has no any usage and no
   usages. *)
Hypothesis HAP : ∀ s i w, AP s -> Fact_argument s i w ∈ L ->
  s_any_usage S s = false ∧ ∀ u, s_usages S s u = false.

Lemma HS : closed (fun _ => false) (graph_of_facts F) S.
Proof. exact (check_closed_sound _ _ T (proj1 HL)). Qed.

Lemma used_code_any (id : code_id) :
  s_has_usage S (Node_code_id id) = true ->
  s_any_usage S (Node_code_id id) = true.
Proof.
  intros H. unfold check_used_code_ids in Hcu. rewrite forallb_forall in Hcu.
  exact (Hcu _ (proj1 (mem_node_In _ _) H)).
Qed.

(* A node with no use aliased to the constants has their usages. *)
Lemma usages_of_alias (a u : node) :
  a ∈ U -> s_usages S a u = true -> s_alias S a consts = true ->
  s_usages S consts u = true.
Proof.
  intros Ha Hu Hal. pose proof (W3P.unused_has_usage F T a Ha) as Hn.
  assert (Ea : s_any_usage S a = false).
  { destruct (s_any_usage S a) eqn:E; [ | reflexivity ].
    rewrite (has_usage_any _ _ _ HS a E) in Hn. discriminate Hn. }
  exact (usages_alias _ _ _ HS a consts u Hu Ea Hal Hc0).
Qed.

(* A node with no use has no any usage. *)
Lemma unused_no_any (a : node) : a ∈ U -> s_any_usage S a = true -> False.
Proof.
  intros Ha E. pose proof (W3P.unused_has_usage F T a Ha) as Hn.
  rewrite (has_usage_any _ _ _ HS a E) in Hn. discriminate Hn.
Qed.

Lemma in_L1' (g : fact) : g ∈ L1 -> g ∈ L1'.
Proof.
  intros H. destruct g;
    first
      [ apply fol_alias; rewrite HE; apply fol_alias; exact H
      | apply fol_use; rewrite HE; apply fol_use; exact H
      | apply fol_accessor; rewrite HE; apply fol_accessor; exact H
      | apply fol_constructor; rewrite HE; apply fol_constructor; exact H
      | apply fol_argument; rewrite HE; apply fol_argument; exact H
      | apply fol_parameter; rewrite HE; apply fol_parameter; exact H
      | apply fol_propagate; rewrite HE; apply fol_propagate; exact H
      | apply fol_alias_if_any_source; rewrite HE;
        apply fol_alias_if_any_source; exact H
      | apply fol_any_usage; rewrite HE; apply fol_any_usage; exact H
      | apply fol_any_source; rewrite HE; apply fol_any_source; exact H
      | apply fol_any_source_if_used; rewrite HE;
        apply fol_any_source_if_used; exact H ].
Qed.

Lemma in_L1 (g : fact) : g ∈ L1' -> g ∈ L1.
Proof.
  intros H. destruct g;
    first
      [ apply fol_alias; rewrite <- HE; apply fol_alias; exact H
      | apply fol_use; rewrite <- HE; apply fol_use; exact H
      | apply fol_accessor; rewrite <- HE; apply fol_accessor; exact H
      | apply fol_constructor; rewrite <- HE; apply fol_constructor; exact H
      | apply fol_argument; rewrite <- HE; apply fol_argument; exact H
      | apply fol_parameter; rewrite <- HE; apply fol_parameter; exact H
      | apply fol_propagate; rewrite <- HE; apply fol_propagate; exact H
      | apply fol_alias_if_any_source; rewrite <- HE;
        apply fol_alias_if_any_source; exact H
      | apply fol_any_usage; rewrite <- HE; apply fol_any_usage; exact H
      | apply fol_any_source; rewrite <- HE; apply fol_any_source; exact H
      | apply fol_any_source_if_used; rewrite <- HE;
        apply fol_any_source_if_used; exact H ].
Qed.

(* A node that a use of code with a use, or any usage, makes used in the
   unit's tables. *)
Lemma use_of_code (i : code_id) (a0 : node) (a u : node) :
  a ∈ U -> renamed r a0 = a -> s_usages S a u = true ->
  s_has_usage S (Node_code_id i) = true ->
  Fact_use (Node_code_id i) a0 ∈ L1' -> s_usages S consts u = true.
Proof.
  intros Ha Ea Hu Hi Huse. apply in_L1 in Huse.
  destruct (Hok _ Huse) as [H | (g & _ & Hp)];
    cbn [rename_fact map_fact] in *;
    rewrite (renamed_code_id' r i Hk), Ea in *.
  - apply fol_use in H. exfalso. apply (unused_no_any a Ha).
    exact (any_usage_use _ _ _ HS _ a Hi H).
  - inversion Hp; subst; pois_tac.
Qed.

Lemma any_of_fact (a0 : node) (a u : node) :
  a ∈ U -> renamed r a0 = a -> s_usages S a u = true ->
  Fact_any_usage a0 ∈ L1' -> s_usages S consts u = true.
Proof.
  intros Ha Ea Hu Hany. apply in_L1 in Hany.
  destruct (Hok _ Hany) as [H | (g & _ & Hp)];
    cbn [rename_fact map_fact] in *; rewrite Ea in *.
  - apply fol_any_usage in H. exfalso. apply (unused_no_any a Ha).
    exact (any_usage_input _ _ _ HS a H).
  - inversion Hp; subst; pois_tac.
Qed.

(* A node with a use is not one with no use. *)
Lemma used_var (a0 a : node) :
  a ∈ U -> renamed r a0 = a ->
  (∃ x, a0 = Node_variable x ∧ s_has_usage S a0 = true) -> False.
Proof.
  intros Ha Ea (x & -> & Hx). rewrite (renamed_variable' r x Hk) in Ea.
  subst a. rewrite (W3P.unused_has_usage F T _ Ha) in Hx. discriminate Hx.
Qed.

Lemma usage_in (a u : node) :
  s_usages S a u = true -> (a, u) ∈ t_usages T.
Proof. intros H. apply (proj1 (mem_pair_In _ _ _)). exact H. Qed.

(* The asked nodes of [FF] have the usages of the constants. *)
Lemma asked_usages_g (a u : node) :
  a ∈ U -> asked_read (fun _ => false) F T FF a = true ->
  s_usages S a u = true -> s_usages S consts u = true.
Proof.
  intros Ha Hask Hu.
  destruct (asked_read_cases F T FF a Hask)
    as [Hin | [(i & Hin) | [(c & Hin) | [(rel & base & b & Hacc & Hcon & Hpr)
                                       | (b & i & w & Hpar & Harg & Hpr)]]]].
  - (* An alias to the constants. *)
    cbn [rename_facts f_alias] in Hin.
    apply in_map_iff in Hin as ([a0 f0] & Heq & Hin0).
    injection Heq as Ea Ef. apply (renamed_to_consts r f0 Hv) in Ef. subst f0.
    apply fol_alias in Hin0.
    destruct (Hok _ Hin0) as [H | (g & _ & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_consts r Hk), Ea in *.
    + apply fol_alias in H.
      exact (usages_of_alias a u Ha Hu (alias_input _ _ _ HS a consts H)).
    + pose proof (Hg _ (in_L1' _ Hin0) eq_refl) as Hpg.
      destruct Hpg as [Hx | [Hany | [(i & Hi & Huse) | (b0 & k & Hc)]]].
      * exfalso. exact (used_var a0 a Ha Ea Hx).
      * exact (any_of_fact a0 a u Ha Ea Hu Hany).
      * exact (use_of_code i a0 a u Ha Ea Hu Hi Huse).
      * apply in_L1 in Hc.
        destruct (Hok _ Hc) as [H' | (g' & _ & Hp')];
          cbn [rename_fact map_fact] in *; rewrite Ea in *.
        -- apply fol_constructor in H'. exfalso.
           unfold returns_unused_ok in Hret. rewrite forallb_forall in Hret.
           specialize (Hret _ H'). cbv beta iota in Hret.
           rewrite (W3P.unused_has_usage F T _ Ha) in Hret.
           cbn [orb] in Hret. rewrite forallb_forall in Hret.
           specialize (Hret _ (usage_in a u Hu)). cbv beta iota in Hret.
           rewrite node_eqb_refl in Hret. discriminate Hret.
        -- inversion Hp'; subst; pois_tac.
  - (* A propagate to the constants. *)
    cbn [rename_facts f_propagate] in Hin.
    apply in_map_iff in Hin as ([[i0 a0] f0] & Heq & Hin0).
    injection Heq as Ei Ea Ef. apply (renamed_to_consts r f0 Hv) in Ef.
    subst f0. apply fol_propagate in Hin0.
    destruct (Hg _ (in_L1' _ Hin0)) as (id & -> & Hid).
    rewrite (renamed_code_id' r id Hk) in Ei. subst i.
    destruct (Hok _ Hin0) as [H | (g & _ & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_code_id' r id Hk), (renamed_consts r Hk), Ea in *.
    + apply fol_propagate in H.
      exact (usages_of_alias a u Ha Hu
               (alias_propagate _ _ _ HS _ a consts (used_code_any id Hid) H)).
    + inversion Hp.
  - (* An alias on any source to the constants. *)
    cbn [rename_facts f_alias_if_any_source] in Hin.
    apply in_map_iff in Hin as ([[c0 a0] f0] & Heq & Hin0).
    injection Heq as Ec Ea Ef. apply (renamed_to_consts r f0 Hv) in Ef.
    subst f0. apply fol_alias_if_any_source in Hin0.
    destruct (Hg _ (in_L1' _ Hin0)) as [E | (m & Em)]; [ | discriminate Em ].
    subst c0.
    destruct (Hok _ Hin0) as [H | (g & _ & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_consts r Hk), Ea in *.
    + apply fol_alias_if_any_source in H.
      exact (usages_of_alias a u Ha Hu
               (alias_if_any_source _ _ _ HS consts a consts Hcs H)).
    + inversion Hp.
  - (* The reader of a field given a constant. *)
    cbn [rename_facts f_accessor] in Hacc.
    apply in_map_iff in Hacc as ([[a0 rel0] base0] & Heq & Hacc0).
    injection Heq as Ea Er Eb. subst rel0. apply fol_accessor in Hacc0.
    assert (HaccF : (a, rel, base) ∈ f_accessor F).
    { destruct (Hok _ Hacc0) as [H | (g & _ & Hp)];
        cbn [rename_fact map_fact] in *; rewrite Ea, Eb in *;
        [ apply fol_accessor; exact H | inversion Hp ]. }
    cbn [rename_facts f_constructor] in Hcon.
    apply in_map_iff in Hcon as ([[b0 rel0] f0] & Heq & Hcon0).
    injection Heq as Eb0 Er Ef. subst rel0.
    apply (renamed_to_consts r f0 Hv) in Ef. subst f0.
    apply fol_constructor in Hcon0.
    assert (Halias : ∀ s, (b, rel, s) ∈ f_constructor F ->
                     s_alias S a s = true).
    { intros s Hs.
      destruct Hpr as [(Hub & Hab) | (Hsb & Hab)].
      - exact (alias_constructor_usage _ _ _ HS b base rel a s Hs Hub Hab
                 HaccF).
      - apply (alias_accessor_source _ _ _ HS base b rel a s HaccF Hsb);
          [ | exact Hs ].
        destruct (s_any_source S base) eqn:E; [ | reflexivity ].
        rewrite (proj2 (W3P.P_any_source F T base) (or_introl E)) in Hab.
        discriminate Hab. }
    destruct (Hok _ Hcon0) as [H | (g & _ & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_consts r Hk), Eb0 in *.
    + apply fol_constructor in H.
      exact (usages_of_alias a u Ha Hu (Halias consts H)).
    + inversion Hp as [ | | b' fl s Hs Hsrc Hreal | | ].
      destruct (Hg _ (in_L1' _ Hacc0) Hreal)
        as [Hx | [(i & Hi & Huse) | (keep & i & Hm & Hi & Hk0 & Hu0 & j & kk
                                     & Erel)]].
      * exfalso. exact (used_var a0 a Ha Ea Hx).
      * exact (use_of_code i a0 a u Ha Ea Hu Hi Huse).
      * (* A parameter of tupled code: its tuple is kept alive, and the
           block gives the [Is_int] read any usage of the constants. *)
        exfalso.
        assert (Hcany : s_any_usage S consts = true).
        { set (keep' := renamed r keep).
          assert (Hkacc : (keep', Field_is_int, base) ∈ f_accessor F).
          { apply in_L1 in Hk0.
            destruct (Hok _ Hk0) as [Hq | (gq & _ & Hp')];
              cbn [rename_fact map_fact] in *; rewrite Eb in *;
              [ apply fol_accessor; exact Hq | inversion Hp' ]. }
          assert (Hkm : keep' <> consts).
          { intros E. destruct Hm as (m & ->). unfold keep', renamed in E.
            destruct (find _ r) as [[x y] | ] eqn:Ef; [ | discriminate E ].
            apply find_some in Ef as [Hinr _].
            destruct (Hv _ Hinr) as (k & Ek). cbn [snd] in Ek.
            rewrite Ek in E. discriminate E. }
          assert (Hkany : s_any_usage S keep' = true).
          { apply in_L1 in Hu0.
            destruct (Hok _ Hu0) as [Hq | (gq & _ & Hp')];
              cbn [rename_fact map_fact] in *;
              rewrite (renamed_code_id' r i Hk) in *.
            - apply fol_use in Hq. exact (any_usage_use _ _ _ HS _ keep' Hi Hq).
            - inversion Hp'. exfalso. unfold keep' in Hkm. congruence. }
          assert (Hkal : ∀ s', (b, Field_is_int, s') ∈ f_constructor F ->
                         s_alias S keep' s' = true).
          { intros s' Hs'.
            destruct Hpr as [(Hub & Hab) | (Hsb & Hab)].
            - exact (alias_constructor_usage _ _ _ HS b base Field_is_int
                       keep' s' Hs' Hub Hab Hkacc).
            - apply (alias_accessor_source _ _ _ HS base b Field_is_int keep'
                       s' Hkacc Hsb); [ | exact Hs' ].
              destruct (s_any_source S base) eqn:E; [ | reflexivity ].
              rewrite (proj2 (W3P.P_any_source F T base) (or_introl E)) in Hab.
              discriminate Hab. }
          assert (Hfu : ∀ s', (b, Field_is_int, s') ∈ f_constructor F ->
                        s_field_used S b Field_is_int = true).
          { intros s' Hs'.
            assert (Hku : s_has_usage S keep' = true)
              by exact (has_usage_any _ _ _ HS _ Hkany).
            destruct (s_any_usage S b) eqn:Eab;
              [ exact (field_used_any_usage _ _ _ HS b Field_is_int s' Hs' Eab
                         eq_refl) | ].
            destruct Hpr as [(Hub & _) | (Hsb & _)];
              [ exact (field_used_usage _ _ _ HS b Field_is_int s' base keep'
                         Hs' Hub Hkacc Hku) | ].
            destruct (proj2 HL base b Hsb) as [IA IU].
            destruct (s_any_usage S base) eqn:Eba;
              [ rewrite (IA eq_refl) in Eab; discriminate Eab | ].
            pose proof (IU Eab base
                          (usages_accessor _ _ _ HS keep' Field_is_int base
                             Hkacc Eba)) as Hub.
            exact (field_used_usage _ _ _ HS b Field_is_int s' base keep' Hs'
                     Hub Hkacc Hku). }
          assert (HcI : Fact_constructor b0 Field_is_int consts ∈ L1).
          { apply in_L1. rewrite Erel in Hcon0.
            exact (Hg _ (in_L1' _ Hcon0)). }
          destruct (Hok _ HcI) as [Hq | (gq & Hgl & Hp')];
            cbn [rename_fact map_fact] in *;
            rewrite (renamed_consts r Hk), Eb0 in *.
          - apply fol_constructor in Hq.
            exact (any_usage_alias _ _ _ HS keep' consts Hkany (Hkal _ Hq)).
          - inversion Hp' as [ | | b'' fl' s' Hs' Hsrc' Hreal' | | ].
            subst gq. apply fol_constructor in Hgl.
            pose proof (any_usage_alias _ _ _ HS keep' s' Hkany (Hkal _ Hgl))
              as Has.
            exfalso. destruct Hs' as [Hs' | Hs'].
            + rewrite (has_usage_any _ _ _ HS s' Has) in Hs'. discriminate Hs'.
            + rewrite (Hfu _ Hgl) in Hs'. discriminate Hs'. }
        rewrite Hc0 in Hcany. discriminate Hcany.
  - (* A parameter given a constant. *)
    cbn [rename_facts f_parameter] in Hpar.
    apply in_map_iff in Hpar as ([[b0 i0] a0] & Heq & Hpar0).
    injection Heq as Eb Ei Ea. subst i0. apply fol_parameter in Hpar0.
    assert (HparF : (b, i, a) ∈ f_parameter F).
    { destruct (Hok _ Hpar0) as [H | (g & _ & Hp)];
        cbn [rename_fact map_fact] in *; rewrite Eb, Ea in *;
        [ apply fol_parameter; exact H | inversion Hp ]. }
    cbn [rename_facts f_argument] in Harg.
    apply in_map_iff in Harg as ([[f0 i0] w0] & Heq & Harg0).
    injection Heq as Ef Ei Ew. subst i0.
    apply (renamed_to_consts r f0 Hv) in Ef. subst f0.
    apply fol_argument in Harg0.
    assert (Hpal : ∀ s, (s, i, w) ∈ f_argument F -> s_alias S a s = true).
    { intros s Hs. destruct Hpr as [(Hub & Hab) | (Hsw & Hab)].
      - exact (alias_parameter_usage _ _ _ HS b w i a s HparF Hub Hab Hs).
      - apply (alias_argument_source _ _ _ HS w b i a s Hs Hsw);
          [ | exact HparF ].
        destruct (s_any_source S w) eqn:E; [ | reflexivity ].
        rewrite (proj2 (W3P.P_any_source F T w) (or_introl E)) in Hab.
        discriminate Hab. }
    destruct (Hok _ Harg0) as [H | (g & Hgl & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_consts r Hk), Ew in *.
    + apply fol_argument in H.
      destruct Hpr as [(Hub & Hab) | (Hsw & Hab)].
      * exact (usages_of_alias a u Ha Hu
                 (alias_parameter_usage _ _ _ HS b w i a consts HparF Hub Hab
                    H)).
      * apply (usages_of_alias a u Ha Hu).
        apply (alias_argument_source _ _ _ HS w b i a consts H Hsw);
          [ | exact HparF ].
        destruct (s_any_source S w) eqn:E; [ | reflexivity ].
        rewrite (proj2 (W3P.P_any_source F T w) (or_introl E)) in Hab.
        discriminate Hab.
    + inversion Hp as [ | | | s i'' w' HA | ]. subst g.
      destruct (HAP s i w HA Hgl) as [Hsa Hsu]. exfalso.
      apply fol_argument in Hgl.
      assert (Ea0 : s_any_usage S a = false).
      { destruct (s_any_usage S a) eqn:E; [ | reflexivity ].
        exfalso. exact (unused_no_any a Ha E). }
      pose proof (usages_alias _ _ _ HS a s u Hu Ea0 (Hpal s Hgl) Hsa) as Hsu'.
      rewrite (Hsu u) in Hsu'. discriminate Hsu'.
Qed.

End Valued.

Section ValuedLeast.

Variable T : tables.
Variables L1 L1' L : list fact.
Variable r : list (node * node).

Local Abbreviation F := (facts_of_list L).
Local Abbreviation FF0 := (facts_of_list L1).
Local Abbreviation FF := (rename_facts r (facts_of_list L1)).
Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation ok := (fun id => s_has_usage S (Node_code_id id) = true).

(* Where an argument may be given poison. *)
Variable AP : node -> Prop.

Hypothesis HL : least_solution (fun _ => false) F T.
Hypothesis Hok : ∀ g, g ∈ L1 -> fact_ok S AP (rename_fact r g) L.
Hypothesis Hk : keys_made r.
Hypothesis Hv : vals_made r.
Hypothesis HE : facts_of_list L1' = facts_of_list L1.
Hypothesis Hg : ∀ g, g ∈ L1' -> W10Sh.good L1' ok S g.
Hypothesis Hret : returns_unused_ok F T = true.
Hypothesis Hcu : check_used_code_ids T = true.
Hypothesis Hc0 : s_any_usage S consts = false.
Hypothesis Hcs : s_any_source S consts = true.
(* An argument that may be given poison has no any usage and no
   usages. *)
Hypothesis HAP : ∀ s i w, AP s -> Fact_argument s i w ∈ L ->
  s_any_usage S s = false ∧ ∀ u, s_usages S s u = false.

Lemma asked_usages (a u : node) :
  a ∈ U -> asked_read (fun _ => false) F T FF a = true ->
  s_usages S a u = true -> s_usages S consts u = true.
Proof.
  exact (asked_usages_g T L1 L1' L r AP (least_tables_ok _ _ HL) Hok Hk Hv HE
           Hg Hret Hcu Hc0 Hcs HAP a u).
Qed.

End ValuedLeast.

Lemma fact_ok_mono_AP (sol : solution) (AP AP' : node -> Prop) (g : fact)
    (L : list fact) :
  (∀ n, AP n -> AP' n) -> fact_ok sol AP g L -> fact_ok sol AP' g L.
Proof.
  intros HA [H | (f & Hf & Hp)]; [ left; exact H | right ].
  exists f. split; [ exact Hf | ].
  destruct Hp;
    [ apply pois_alias | apply pois_use | apply pois_constructor
    | apply pois_argument; apply HA | apply pois_any_usage ]; assumption.
Qed.

(* [plain_read_valued_statement] for tables that pass [tables_ok],
   [reads_rest], [callees_used] and [check_used_code_ids], as least tables
   and those of the compiler's schedule do. *)
Lemma plain_read_valued_g
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok
    (args_kept (traverse_unit flag u e) (solution_of_tables T))
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  tables_ok (traverse_unit flag u e) T ->
  W9P.reads_rest (fun _ => false) (traverse_unit flag u e) T = true ->
  callees_used T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
  = true ->
  check_used_code_ids T = true ->
  valued_unit e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hco HL Hreads Hcal Hcu Hvu Hret.
  pose proof (consts_source_unit flag u e Hpu) as Hcs0.
  assert (E1 : first_rebuild flag u e T cannot_change pdc
               = rebuild_unit (traverse_unit flag u e) (solution_of_tables T)
                   pdc e).
  { unfold first_rebuild, rebuild_unit_cc_from_tables.
    apply FlambdaReaperCallingConventionsProofs.rebuild_unit_cc_unchanged.
    exact Hcc. }
  destruct (W10Sh.rebuilt_good flag u e (traverse_unit flag u e)
              (solution_of_tables T) pdc
              (args_kept (traverse_unit flag u e) (solution_of_tables T))
              (W10Sh.args_kept_callee _ _) Hpu Hvu Hpr)
    as (L1' & HF1' & Hgood).
  { rewrite <- E1. exact Hco. }
  destruct (W10R.plain_unit_facts_rebuilt flag (fun _ => false) u e T
              cannot_change pdc (fun _ => False)
              (args_kept (traverse_unit flag u e) (solution_of_tables T))
              (fun _ => true)
              (fun en ap _ Hck H =>
                 eq_ind_r
                   (fun l => Forall2 (arg_le (fun _ => False)) l (ap_args ap))
                   (forall2_arg_le_refl (fun _ => False) (ap_args ap))
                   (rebuild_arguments_kept _ _ en ap
                      (W10R.args_kept_rebuilt _ _ _ _ _ _ en ap Hck H)))
              Hco (unit_calls_ok_true e) Hpu Hcc Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hv & Hok).
  assert (HE : facts_of_list L1' = facts_of_list L1).
  { rewrite <- HF1', <- HF1, E1. reflexivity. }
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (W6P.aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  assert (Hok' : ∀ g, g ∈ L1 ->
                 fact_ok (solution_of_tables T)
                   (fun n => s_has_usage (solution_of_tables T) n = false)
                   (rename_fact r g) L)
    by (intros g Hg; exact (fact_ok_mono_AP _ _ _ _ _
                              (fun n (H : False) => False_ind _ H) (Hok g Hg))).
  rewrite HF1 in Hal |- *. rewrite HF in HL, Hreads, Hal, Hret, Hcs0 |- *.
  pose proof (check_closed_sound _ _ T (proj1 HL)) as HS.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply W6P.facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r _ eq_refl HS Hok).
    - exact (sites_met_from_g T L1 L r HL Hok). }
  unfold analysis_within_read. rewrite Hfp, andb_true_r.
  rewrite (read_of_rest_dropped_g T L1 L r HL Hok' Hreads Hfp Hal).
  unfold read_usages_ok. apply orb_true_iff.
  destruct (s_any_usage (solution_of_tables
                           (poisoned_tables (facts_of_list L) T)) consts)
    eqn:Ec; [ left; reflexivity | right ].
  rewrite (W3P.P_any_usage _ T consts) in Ec.
  assert (Hcs : s_any_source (solution_of_tables T) consts = true)
    by exact (any_source_input _ _ _ HS consts Hcs0).
  apply forallb_forall. intros [a u0] Hin. cbv beta iota.
  destruct (mem_node a (read_unused (fun _ => false) (facts_of_list L) T
                          (rename_facts r (facts_of_list L1)))) eqn:Ea;
    [ | reflexivity ].
  cbn [negb orb]. apply mem_node_In in Ea.
  apply (proj1 (W9PP.in_read _ _ _ _ a)) in Ea as [HaU Hask].
  exact (asked_usages_g T L1 L1' L r (fun _ => False) HL Hok Hk Hv HE Hgood
           Hret
           Hcu Ec Hcs (fun s i w (H : False) => False_ind _ H) a u0
           HaU Hask (proj2 (mem_pair_In _ _ _) Hin)).
Qed.

Theorem plain_read_valued : plain_read_valued_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL.
  exact (plain_read_valued_g flag u e T cannot_change pdc Hpu Hcc Hpr Hco
           (least_tables_ok _ _ HL)
           (W9P.plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
           (W7P.plain_callees_used flag u e T cannot_change pdc Hpu Hcc Hpr
              HL)
           (FlambdaReaperWrapperShapeProofs.traverse_used_code_ids flag
              (fun _ => false) u e T W5P.no_local_slots HL)).
Qed.

Theorem plain_valued_flow3_refines_cc :
  plain_valued_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_read_valued flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w10.
Qed.

Theorem plain_valued_flow3_observably_local :
  plain_valued_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_read_valued flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w10.
Qed.

Theorem plain_valued_flow3_refines_observably :
  plain_valued_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_read_valued flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w10.
Qed.

Theorem plain_valued_never_refines_cc :
  plain_valued_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_read_valued flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w10.
Qed.

Theorem plain_valued_never_observably_local :
  plain_valued_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_read_valued flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w10.
Qed.

Theorem plain_valued_never_refines_observably :
  plain_valued_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_read_valued flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w10.
Qed.

Theorem valued_examples : valued_examples_statement.
Proof.
  split; [ split; vm_compute; reflexivity | ].
  split; [ split; vm_compute; reflexivity | ].
  split; [ split; vm_compute; reflexivity | ].
  split; [ split; vm_compute; reflexivity | ].
  split; [ split; vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

Theorem plain_read_valued_dropped : plain_read_valued_dropped_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hdr Hcnc HL Hvu Hret Hnu.
  pose proof (W9P.plain_unit_reads_rest flag u e T pdc Hpu Hpr HL) as Hreads.
  pose proof (W7P.plain_callees_used flag u e T cannot_change pdc Hpu Hcc Hpr
                HL) as Hcal.
  pose proof (consts_source_unit flag u e Hpu) as Hcs0.
  pose proof (FlambdaReaperWrapperShapeProofs.traverse_used_code_ids flag
                (fun _ => false) u e T W5P.no_local_slots HL) as Hcu.
  assert (E1 : first_rebuild flag u e T cannot_change pdc
               = rebuild_unit (traverse_unit flag u e) (solution_of_tables T)
                   pdc e).
  { unfold first_rebuild, rebuild_unit_cc_from_tables.
    apply FlambdaReaperCallingConventionsProofs.rebuild_unit_cc_unchanged.
    exact Hcc. }
  destruct (W10Sh.rebuilt_good flag u e (traverse_unit flag u e)
              (solution_of_tables T) pdc callee_not_constant
              (fun ap H => H) Hpu Hvu Hpr)
    as (L1' & HF1' & Hgood).
  { rewrite <- E1. exact Hcnc. }
  destruct (W10R.plain_unit_facts_rebuilt flag (fun _ => false) u e T
              cannot_change pdc
              (fun n => s_has_usage (solution_of_tables T) n = false)
              (fun _ => true)
              (dropped_unused (traverse_unit flag u e) (solution_of_tables T))
              (fun en ap Hd _ _ => rebuild_arguments_dropped _ _ en ap Hd)
              (unit_calls_ok_true _) Hdr Hpu Hcc Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hv & Hok).
  assert (HE : facts_of_list L1' = facts_of_list L1).
  { rewrite <- HF1', <- HF1, E1. reflexivity. }
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (W6P.aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  rewrite HF1 in Hal |- *.
  rewrite HF in HL, Hreads, Hal, Hret, Hcs0, Hnu |- *.
  pose proof (check_closed_sound _ _ T (proj1 HL)) as HS.
  pose proof (least_tables_ok _ _ HL) as HT.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply W6P.facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r _ eq_refl HS Hok).
    - exact (sites_met_dropped T L1 L r HT Hok Hreads). }
  unfold analysis_within_read. rewrite Hfp, andb_true_r.
  rewrite (read_of_rest_dropped T L1 L r HL Hok Hreads Hfp Hal).
  unfold read_usages_ok. apply orb_true_iff.
  destruct (s_any_usage (solution_of_tables
                           (poisoned_tables (facts_of_list L) T)) consts)
    eqn:Ec; [ left; reflexivity | right ].
  rewrite (W3P.P_any_usage _ T consts) in Ec.
  assert (Hcs : s_any_source (solution_of_tables T) consts = true)
    by exact (any_source_input _ _ _ HS consts Hcs0).
  assert (HAP : ∀ s i w,
             s_has_usage (solution_of_tables T) s = false ->
             Fact_argument s i w ∈ L ->
             s_any_usage (solution_of_tables T) s = false
             ∧ ∀ u0, s_usages (solution_of_tables T) s u0 = false).
  { intros s i w Hs Hin. split.
    - destruct (s_any_usage (solution_of_tables T) s) eqn:E;
        [ | reflexivity ].
      rewrite (has_usage_any _ _ _ HS s E) in Hs. discriminate Hs.
    - intros u0. unfold unused_args_no_usages in Hnu.
      rewrite forallb_forall in Hnu.
      specialize (Hnu _ (proj2 (fol_argument L s i w) Hin)).
      cbv beta iota in Hnu. rewrite Hs in Hnu. cbn [orb] in Hnu.
      rewrite forallb_forall in Hnu.
      destruct (s_usages (solution_of_tables T) s u0) eqn:Eu;
        [ | reflexivity ].
      specialize (Hnu _ (proj1 (mem_pair_In _ _ _) Eu)). cbv beta iota in Hnu.
      rewrite node_eqb_refl in Hnu. discriminate Hnu. }
  apply forallb_forall. intros [a u0] Hin. cbv beta iota.
  destruct (mem_node a (read_unused (fun _ => false) (facts_of_list L) T
                          (rename_facts r (facts_of_list L1)))) eqn:Ea;
    [ | reflexivity ].
  cbn [negb orb]. apply mem_node_In in Ea.
  apply (proj1 (W9PP.in_read _ _ _ _ a)) in Ea as [HaU Hask].
  exact (asked_usages T L1 L1' L r _ HL Hok Hk Hv HE Hgood Hret Hcu Ec Hcs
           HAP a u0 HaU Hask (proj2 (mem_pair_In _ _ _) Hin)).
Qed.

Theorem dropped_valued_examples : dropped_valued_examples_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.
