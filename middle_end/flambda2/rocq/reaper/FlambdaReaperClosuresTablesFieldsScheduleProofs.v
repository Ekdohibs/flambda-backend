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

(* The proofs of FlambdaReaperClosuresTablesFieldsScheduleSpec.v: those of
   FlambdaReaperClosuresTablesFieldsProofs.v, with [types_facts] of the
   tables of the schedule (FlambdaReaperTypesScheduleProofs.v) in place of
   [least_either], and the refinements of
   FlambdaReaperClosuresTablesScheduleSpec.v. Nothing here needs
   review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperLeastSpec FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesClosuresSpec FlambdaReaperClosuresTablesSpec
  FlambdaReaperClosuresTablesFieldsSpec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperTypesProofs
  FlambdaReaperTypesSpec FlambdaReaperTypesTraversalSpec
  FlambdaReaperTypesTraversalProofs FlambdaReaperUnboxingProofs
  FlambdaReaperUnboxingRefinesProofs FlambdaReaperClosuresExactProofs
  FlambdaReaperRebuildProofs FlambdaReaperLeastProofs
  FlambdaReaperClosuresTablesProofs.
From OxCamlFlambda2 Require Import FlambdaReaperSolutionProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxingFuelSpec
  FlambdaReaperUnboxingFuelProofs.
From OxCamlFlambda2 Require Import FlambdaReaperClosuresTablesFieldsProofs
  FlambdaReaperScheduleSpec FlambdaReaperClosuresTablesFieldsScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperTypesScheduleProofs
  FlambdaReaperTypesScheduleChangedProofs
  FlambdaReaperClosuresTablesScheduleProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module STS.
  Import FlambdaReaperTypesScheduleProofs.
  Abbreviation types_facts_of_schedule :=
    types_facts_of_schedule (only parsing).
  Abbreviation tf_field_used_top_any_usage :=
    tf_field_used_top_any_usage (only parsing).
  Abbreviation tf_field_used_as_alias := tf_field_used_as_alias (only parsing).
End STS.
Module STC.
  Import FlambdaReaperTypesScheduleChangedProofs.
  Abbreviation gfoc_used := gfoc_used (only parsing).
End STC.
Module SCT.
  Import FlambdaReaperClosuresTablesScheduleProofs.
  Abbreviation schedule_repr_frag_refines_cc :=
    schedule_repr_frag_refines_cc (only parsing).
  Abbreviation schedule_repr_frag_observably :=
    schedule_repr_frag_observably (only parsing).
  Abbreviation schedule_repr_frag_local :=
    schedule_repr_frag_local (only parsing).
End SCT.

Section Let_fields.

Variable is_local : field -> bool.
Variable u : unit_interface.
Variable e : expr.
Variable T : tables.
Variable cannot_change : list node.
Variable max_unbox_size : nat.
Variable lambda_lifting : bool.
Variable dominated : list (node * node).
Variable to_unbox tcr : list node.
Variable x : variable.
Variable slot : function_slot.
Variable decls : list (function_slot * code_id).
Variable vs : list (value_slot * simple).
Variable r : closure_repr.

Abbreviation F := (traverse_unit Auto u e).
Abbreviation G := (graph_of_facts F).
Abbreviation sol := (solution_of_tables T).
Abbreviation fsf a g b := (g_constructor G a (Field_function_slot g) b).

Hypothesis Hflow : in_flow_fragment e = true.
Hypothesis Hwfu : well_formed_unit u e = true.
Hypothesis Honce : variables_bound_once e = true.
Hypothesis Hsched : schedule_solution is_local F T.
Hypothesis Htables :
  analysis_tables is_local F T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox tcr
  = true.
Hypothesis Hx : (x, Closure_of_set slot decls vs) ∈ let_bindings e.
Hypothesis Hlk :
  Keyed.lookup node_eqb (Node_variable x)
    (unit_changed_representations is_local F T dominated to_unbox tcr e)
  = Some r.

Lemma sched_closed_tables : closed is_local G sol.
Proof. exact (check_closed_sound is_local F T (proj2 Hsched)). Qed.

Lemma sched_sets_of_traversal :
  FlambdaReaperTypesTraversalSpec.function_slots_of_sets G.
Proof. exact (TTP.function_slots_of_sets_traversal u e Hflow Hwfu Honce). Qed.

(* A field of [r] is a value slot read from a closure of the set of an
   allocation [x0] of [tcr], which holds it, and of which [x] is a
   closure. *)
Lemma sched_field_origin (f : field) (uf : unboxed_field) :
  (f, uf) ∈ cr_fields r ->
  ∃ (x0 : node) (w : value_slot) (use : field_use) (from : node),
    f = Field_value_slot w ∧ x0 ∈ tcr
    ∧ (f, use)
      ∈ get_fields_of_constructors F T is_local
          (map snd (set_function_slots F x0))
    ∧ (x0, f, from) ∈ f_constructor F
    ∧ ∃ g : function_slot, fsf x0 g (Node_variable x).
Proof.
  intros Hfu.
  pose proof (CTP.closure_let_self u e x slot decls vs Hflow Hwfu Hx) as Hxx.
  unfold unit_changed_representations in Hlk.
  apply (keyed_lookup_in node_eqb TP.node_eqb_decides) in Hlk.
  destruct (reprs_in _ _ _ _ _ _ _ _ _ _ Hlk)
    as (x0 & f0 & g & n' & Hx0 & Hg & Hd & Hfields).
  rewrite (TTP.dominated_self is_local F T dominated sched_closed_tables
             (tables_dominated _ _ _ _ _ _ _ _ _ Htables) f0 (Node_variable x)
             (Node_variable x) slot Hxx Hd)
    in Hg.
  rewrite Hfields in Hfu.
  destruct (mk_field_source _ _ _ _ _ _ _ _ _ _ _ Hfu) as [Hdata Hsrc].
  destruct (source_constructor _ _ _ _ Hsrc) as (from & Hfrom).
  pose proof (tcr_not_block _ _ _ _ _ _ _ _ _ Htables x0 from f Hx0 Hfrom)
    as Hnb.
  destruct (URP.mk_unboxed_fields_in _ _ _ _ _ _ _ _ _ _ _ Hfu)
    as (use & Huse).
  destruct f as [i k | w | fs | | | | cw | rc | ];
    try discriminate Hdata; try discriminate Hnb.
  exists x0, w, use, from.
  split; [ reflexivity | split; [ exact Hx0 | split; [ exact Huse | ] ] ].
  split; [ exact Hfrom | ].
  exists g. exact (TP.set_function_slots_in F x0 g _ Hg).
Qed.

(* The closures of the set of [x0] are those of [x]. *)
Lemma sched_closure_of_x (x0 c : node) (g : function_slot) :
  fsf x0 g (Node_variable x) -> c ∈ map snd (set_function_slots F x0) ->
  ∃ g' : function_slot, fsf (Node_variable x) g' c.
Proof.
  intros Hx0x Hc. apply in_map_iff in Hc as ([g' c'] & Ec & Hc).
  cbn [snd] in Ec. subst c'.
  pose proof (TP.set_function_slots_in F x0 g' c Hc) as Hx0c.
  exists g'.
  exact (proj1 ((proj2 (proj2 sched_sets_of_traversal)) x0 (Node_variable x) c g
                  g' Hx0x) Hx0c).
Qed.

Lemma sched_in_set_closure_nodes (c : node) (g : function_slot) :
  fsf (Node_variable x) g c -> c ∈ set_closure_nodes F (Node_variable x).
Proof.
  intros H. unfold set_closure_nodes. right. apply in_flat_map.
  exists (Node_variable x, Field_function_slot g, c).
  split; [ exact H | ]. rewrite node_eqb_refl. cbn. left. reflexivity.
Qed.

End Let_fields.

Theorem schedule_changed_field_used : schedule_changed_field_used_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr x slot decls vs r [f uf] Hflow Hwfu Honce Hsched Htables Hx
    Hlk Hfu.
  destruct (sched_field_origin is_local u e T cannot_change max_unbox_size
              lambda_lifting dominated to_unbox tcr x slot decls vs r Hflow
              Hwfu Hsched Htables Hx Hlk f uf Hfu)
    as (x0 & w & use & from & -> & Hx0 & Huse & _ & g & Hx0x).
  exists w, uf. split; [ reflexivity | ].
  destruct (STC.gfoc_used is_local _ T []
              (STS.types_facts_of_schedule _ _ _ Hsched) _ _ _ Huse)
    as (c & Hc & Hused).
  destruct (sched_closure_of_x u e x Hflow Hwfu Honce x0 c g Hx0x Hc)
    as (g' & Hxc).
  apply existsb_exists. exists c.
  split; [ exact (sched_in_set_closure_nodes u e x c g' Hxc) | exact Hused ].
Qed.

(* A field with a use at a closure of [cl]: what the closure holds there
   has a use. *)
Lemma sched_gfoc_holds_used (is_local : field -> bool) (F : facts) (T : tables)
    (cl : list node) (f : field) (use : field_use) :
  schedule_solution is_local F T ->
  (f, use) ∈ get_fields_of_constructors F T is_local cl ->
  ∃ c : node,
    c ∈ cl
    ∧ ∀ from : node,
        g_constructor (graph_of_facts F) c f from ->
        s_has_usage (solution_of_tables T) from = true.
Proof.
  intros Hsched Huse.
  pose proof (check_closed_sound is_local F T (proj2 Hsched)) as Hc.
  destruct (TP.gfoc_spec is_local F T [] cl f use Huse) as [_ Hu].
  destruct use as [ | flow_to].
  - destruct Hu as (c & Hcl & Htop). exists c. split; [ exact Hcl | ].
    intros from Hcons. apply (has_usage_any _ _ _ Hc).
    exact (STS.tf_field_used_top_any_usage
             is_local F T (STS.types_facts_of_schedule _ _ _ Hsched) [] c
             from f Htop Hcons).
  - destruct Hu as (Hne & Hnot & Hiff).
    destruct flow_to as [ | y ys]; [ exfalso; apply Hne; reflexivity | ].
    destruct (proj1 (Hiff y) (or_introl eq_refl)) as (c & Hcl & Hy).
    exists c. split; [ exact Hcl | ].
    intros from Hcons.
    destruct (STS.tf_field_used_as_alias
                is_local F T (STS.types_facts_of_schedule _ _ _ Hsched) [] c
                from y f Hy Hcons (Hnot c Hcl))
      as (Hhu & _ & Hal).
    exact (has_usage_alias _ _ _ Hc y from Hhu Hal).
Qed.

Theorem schedule_changed_field_kept : schedule_changed_field_kept_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr x slot decls vs r w uf a Hflow Hwfu Honce Hsched Htables Hx
    Hlk Hfu Hw.
  set (F := traverse_unit Auto u e) in *.
  destruct (sched_field_origin is_local u e T cannot_change max_unbox_size
              lambda_lifting dominated to_unbox tcr x slot decls vs r Hflow
              Hwfu Hsched Htables Hx Hlk _ uf Hfu)
    as (x0 & w' & use & from & Ew & Hx0 & Huse & Hfrom & g & Hx0x).
  injection Ew as <-.
  destruct (sched_gfoc_holds_used is_local F T _ _ use Hsched Huse)
    as (c & Hc & Hcu).
  destruct (sched_closure_of_x u e x Hflow Hwfu Honce x0 c g Hx0x Hc)
    as (g' & Hxc).
  (* The allocation of [x] holds exactly the facts of its set. *)
  assert (Hold : CE.no_old_sets e).
  { pose proof Hflow as Hf. unfold in_flow_fragment in Hf.
    apply andb_true_iff in Hf as [Hf _].
    exact (proj1 (CE.fragment_no_old_sets _ _ _) e Hf). }
  assert (Hnl : NoDup (map fst (let_bindings e))).
  { pose proof Honce as Ho. unfold variables_bound_once in Ho.
    apply distinct_NoDup in Ho. exact (NoDup_app_remove_r _ _ Ho). }
  assert (Hns : NoDup (map fst (CE.sym_bindings e))).
  { rewrite (proj1 CE.sym_bindings_static_names e Hold).
    apply distinct_NoDup. pose proof Hwfu as Hwf.
    unfold well_formed_unit in Hwf.
    repeat (apply andb_true_iff in Hwf as [Hwf ?]).
    assumption. }
  destruct (CE.traverse_unit_groups Auto u e Hnl Hns Hold)
    as (Gs & acc & HF & Hinv & _).
  pose proof (CE.closure_node_exact e Hnl Gs acc Hinv x slot decls vs Hx)
    as Hex.
  fold F in HF. rewrite <- HF in Hex.
  destruct Hex as (E1 & _ & E3 & E4).
  pose proof (CTP.closure_let_self u e x slot decls vs Hflow Hwfu Hx) as Hxx.
  destruct (TTP.function_slots_mutual_traversal u e Hflow Hwfu Honce x0
              (Node_variable x) g Hx0x)
    as (g0 & Hxx0).
  pose proof (proj1 (proj2 (E3 g0 x0 Hxx0) w from) Hfrom) as Hxw.
  destruct (E4 w from Hxw) as [Hkeep _].
  (* The edges of the [Let]: [x] holds at [w] what [vs] has there. *)
  destruct (proj1 (is_bound_lookup slot decls) (E1 slot _ Hxx)) as (id0 & Hl).
  destruct (FP.traverse_unit_facts Auto u e True Hflow (or_introl I))
    as (noted & deps & cds & Hedges & _).
  destruct (proj1 (CTP.let_edges _ noted deps cds _ _ _ True False) e None
              (unit_conts u) Hedges x _ Hx)
    as (ctx & Hset).
  cbn [FP.named_edges] in Hset.
  destruct (Hset id0 Hl) as (sites & Hsx & Hall).
  destruct (Hall slot id0 Hl) as (_ & _ & Hvs).
  destruct (Hvs w a Hw Hkeep) as [Ha _]. rewrite Hsx in Ha.
  pose proof (proj2 (proj2 (E3 g' c Hxc) w (node_of_simple a)) Ha) as Hca.
  pose proof (Hcu _ Hca) as Hu.
  destruct a as [z | sym | k]; cbn [kept_name node_of_simple] in *;
    [ exact Hu | exact Hu | reflexivity ].
Qed.

Theorem schedule_repr_unboxing_frag2_sound :
  schedule_repr_unboxing_frag2_sound_statement.
Proof.
  intros nr is_local u e T cannot_change max_unbox_size lambda_lifting
    code_deps dominated to_unbox tcr Hflow Hwfu Honce Hsched Htables H.
  unfold repr_unboxing_frag2_nr in H. unfold repr_unboxing_frag_nr.
  apply andb_true_iff in H as [H Huses]. rewrite Huses, andb_true_r.
  refine (proj1 (frag2_mono _ _ _ _ _ _ _ _ _ _ (let_bindings e) _) e [] []
            (fun p Hp => Hp) H).
  intros x kind d body r Hx Hch Hfrag.
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c | mf mt c];
    cbn [changed_set_frag2_ok] in Hfrag; try discriminate Hfrag.
  unfold changed_name, changed_of_node in Hch.
  cbn [changed_set_frag_ok].
  apply andb_true_iff in Hfrag as [Hfrag Hfields].
  rewrite Hfrag. cbn [andb].
  rewrite forallb_forall in Hfields |- *. intros [f uf] Hfu.
  specialize (Hfields _ Hfu).
  destruct (schedule_changed_field_used
              is_local u e T cannot_change max_unbox_size
              lambda_lifting dominated to_unbox tcr x slot decls vs r (f, uf)
              Hflow Hwfu Honce Hsched Htables Hx Hch Hfu)
    as (w & uf' & Efu & Hused).
  injection Efu as -> <-.
  cbn [repr_field_frag_ok] in Hfields. cbn [repr_field_ok].
  rewrite Hused. cbn [andb].
  destruct (lookup w vs) as [a | ] eqn:Hw; [ | discriminate Hfields ].
  pose proof (schedule_changed_field_kept
                is_local u e T cannot_change max_unbox_size
                lambda_lifting dominated to_unbox tcr x slot decls vs r w uf a
                Hflow Hwfu Honce Hsched Htables Hx Hch Hfu Hw)
    as Hk.
  destruct uf as [v | nested]; [ rewrite Hfields, Hk; reflexivity | ].
  destruct a as [b | sym | k]; try discriminate Hfields.
  destruct (fields_of _ b) as [fb | ] eqn:Hfb; [ | discriminate Hfields ].
  cbn [kept_name] in Hk. rewrite Hk, Hfields. cbn [andb].
  unfold not_changed, changed_name, changed_of_node.
  rewrite (unboxed_changed_disjoint is_local _ T cannot_change max_unbox_size
             lambda_lifting dominated to_unbox tcr e (Node_variable b) Htables).
  - reflexivity.
  - unfold fields_of in Hfb. rewrite Hfb. discriminate.
Qed.

(* ======================================================================== *)
(* The refinement                                                           *)
(* ======================================================================== *)

Theorem schedule_repr_frag2_refines_cc :
  schedule_repr_frag2_refines_cc_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr pdc nr Hloc Hflow Hwfu Honce Hsched Hcc Htables Hfrag Hreads.
  exact (SCT.schedule_repr_frag_refines_cc is_local u e T cannot_change
           dominated to_unbox tcr pdc nr Hloc Hflow Hwfu Honce Hsched Hcc
           (tables_dominated _ _ _ _ _ _ _ _ _ Htables)
           (schedule_repr_unboxing_frag2_sound nr is_local u e T cannot_change
              max_unbox_size lambda_lifting _ dominated to_unbox tcr Hflow
              Hwfu Honce Hsched Htables Hfrag)
           Hreads).
Qed.

Theorem schedule_repr_frag2_observably :
  schedule_repr_frag2_observably_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr pdc nr Hloc Hproj Hflow Hany Hres Hwfu Honce Hexits Hsched
    Hcc Hexact Hccc Hwidgets Htables Hfrag Hreads.
  exact (SCT.schedule_repr_frag_observably is_local u e T cannot_change
           dominated to_unbox tcr pdc nr Hloc Hproj Hflow Hany Hres Hwfu Honce
           Hexits Hsched Hcc Hexact Hccc Hwidgets
           (tables_dominated _ _ _ _ _ _ _ _ _ Htables)
           (schedule_repr_unboxing_frag2_sound nr is_local u e T cannot_change
              max_unbox_size lambda_lifting _ dominated to_unbox tcr Hflow
              Hwfu Honce Hsched Htables Hfrag)
           Hreads).
Qed.

Theorem schedule_repr_frag2_local : schedule_repr_frag2_local_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting dominated
    to_unbox tcr pdc nr Hloc Hflow Hany Hres Hwfu Honce Hexits Hsched Hcc
    Hlocal Hexact Hccc Hwidgets Htables Hfrag Hreads.
  exact (SCT.schedule_repr_frag_local is_local u e T cannot_change dominated
           to_unbox tcr pdc nr Hloc Hflow Hany Hres Hwfu Honce Hexits Hsched
           Hcc Hlocal Hexact Hccc Hwidgets
           (tables_dominated _ _ _ _ _ _ _ _ _ Htables)
           (schedule_repr_unboxing_frag2_sound nr is_local u e T cannot_change
              max_unbox_size lambda_lifting _ dominated to_unbox tcr Hflow
              Hwfu Honce Hsched Htables Hfrag)
           Hreads).
Qed.
